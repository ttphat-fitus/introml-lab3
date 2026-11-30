"""Classification metrics for benchmark result artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score


def classification_metrics(
    targets: np.ndarray,
    scores: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    predictions = np.asarray(scores).argmax(axis=1)
    labels = list(range(len(class_names)))
    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }
    matrix = confusion_matrix(targets, predictions, labels=labels)
    return {
        "top1_accuracy": float(accuracy_score(targets, predictions)),
        "mean_per_class_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "predictions": predictions.astype(int).tolist(),
    }


# --- R19: uncertainty and paired significance from per-example predictions -------------------------------------
#
# All functions below take integer label arrays (targets, predictions), not scores, so they work on the
# `.predictions.jsonl` sidecars written by every test run. Two sources of uncertainty are kept apart:
#   * test-sample uncertainty for ONE fitted model: `bootstrap_ci`, `paired_bootstrap_delta`, `mcnemar_test`;
#   * training-seed variation across few-shot draws: `seed_mean_ci` over per-seed values.

STAT_METRICS = ("top1_accuracy", "mean_per_class_accuracy")
_BOOTSTRAP_BATCH_ELEMENTS = 2_000_000   # resampled examples held in memory at once


def _labels(targets: Any, *predictions: Any) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(value) for value in (targets, *predictions))
    first = arrays[0]
    if first.ndim != 1 or first.size == 0:
        raise ValueError("Statistics need nonempty 1-D label arrays")
    for value in arrays:
        if value.shape != first.shape or value.dtype.kind not in "iu" or np.any(value < 0):
            raise ValueError("Targets and predictions must be aligned nonnegative integer label arrays")
    return arrays


def _check_metric(metric: str) -> None:
    if metric not in STAT_METRICS:
        raise ValueError(f"Unsupported metric {metric!r}; use one of {STAT_METRICS}")


def _check_confidence(confidence: float, n_resamples: int | None = None) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if n_resamples is not None and n_resamples < 1:
        raise ValueError("n_resamples must be positive")


def metric_from_predictions(targets: Any, predictions: Any, metric: str = "top1_accuracy") -> float:
    """Top-1 accuracy, or mean per-class accuracy over the classes present in `targets`."""
    _check_metric(metric)
    truth, predicted = _labels(targets, predictions)
    correct = (truth == predicted).astype(np.float64)
    if metric == "top1_accuracy":
        return float(correct.mean())
    classes, inverse = np.unique(truth, return_inverse=True)
    return float(np.mean(np.bincount(inverse, weights=correct) / np.bincount(inverse)))


def _resampled_metric(inverse: np.ndarray, n_classes: int, values: np.ndarray, metric: str,
                      n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Metric of `values` (per-example correctness or correctness difference) on bootstrap resamples."""
    n = values.size
    out = np.empty(n_resamples, dtype=np.float64)
    batch = max(1, _BOOTSTRAP_BATCH_ELEMENTS // n)
    for start in range(0, n_resamples, batch):
        rows = min(batch, n_resamples - start)
        index = rng.integers(0, n, size=(rows, n))
        if metric == "top1_accuracy":
            out[start:start + rows] = values[index].mean(axis=1)
            continue
        keys = (np.arange(rows)[:, None] * n_classes + inverse[index]).ravel()
        totals = np.bincount(keys, minlength=rows * n_classes).reshape(rows, n_classes)
        hits = np.bincount(keys, weights=values[index].ravel(), minlength=rows * n_classes).reshape(rows, n_classes)
        present = totals > 0     # a class absent from a resample is skipped, as in metric_from_predictions
        per_class = np.divide(hits, totals, out=np.zeros_like(hits), where=present)
        out[start:start + rows] = per_class.sum(axis=1) / present.sum(axis=1)
    return out


def _percentile_interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)


def bootstrap_ci(targets: Any, predictions: Any, *, metric: str = "top1_accuracy", n_resamples: int = 10_000,
                 confidence: float = 0.95, seed: int = 0) -> dict[str, Any]:
    """Percentile bootstrap CI over test examples (resampled with replacement) for one model."""
    _check_metric(metric)
    _check_confidence(confidence, n_resamples)
    truth, predicted = _labels(targets, predictions)
    _, inverse = np.unique(truth, return_inverse=True)
    correct = (truth == predicted).astype(np.float64)
    samples = _resampled_metric(inverse, int(inverse.max()) + 1, correct, metric, n_resamples,
                                np.random.default_rng(seed))
    low, high = _percentile_interval(samples, confidence)
    return {"metric": metric, "point": metric_from_predictions(truth, predicted, metric), "low": low, "high": high,
            "confidence": confidence, "method": "percentile_bootstrap_over_test_examples",
            "n_resamples": n_resamples, "seed": seed, "n": int(truth.size)}


def paired_bootstrap_delta(targets: Any, reference: Any, other: Any, *, metric: str = "top1_accuracy",
                           n_resamples: int = 10_000, confidence: float = 0.95, seed: int = 0) -> dict[str, Any]:
    """CI of metric(other) - metric(reference); both models are scored on the SAME resampled examples."""
    _check_metric(metric)
    _check_confidence(confidence, n_resamples)
    truth, ref, alt = _labels(targets, reference, other)
    _, inverse = np.unique(truth, return_inverse=True)
    difference = (alt == truth).astype(np.float64) - (ref == truth).astype(np.float64)
    # Both metrics are linear in per-example correctness within a resample, so the delta is the metric of
    # the per-example difference (with identical class counts for both models).
    samples = _resampled_metric(inverse, int(inverse.max()) + 1, difference, metric, n_resamples,
                                np.random.default_rng(seed))
    low, high = _percentile_interval(samples, confidence)
    point = metric_from_predictions(truth, alt, metric) - metric_from_predictions(truth, ref, metric)
    return {"metric": metric, "delta_other_minus_reference": point, "low": low, "high": high,
            "confidence": confidence, "method": "paired_percentile_bootstrap_over_test_examples",
            "n_resamples": n_resamples, "seed": seed, "n": int(truth.size)}


def mcnemar_test(targets: Any, reference: Any, other: Any) -> dict[str, Any]:
    """Exact two-sided McNemar test: binomial(0.5) test on the discordant pairs of per-example correctness."""
    from scipy.stats import binomtest
    truth, ref, alt = _labels(targets, reference, other)
    ref_correct, alt_correct = ref == truth, alt == truth
    only_reference = int(np.sum(ref_correct & ~alt_correct))
    only_other = int(np.sum(~ref_correct & alt_correct))
    discordant = only_reference + only_other
    p_value = 1.0 if discordant == 0 else float(binomtest(only_reference, discordant, 0.5).pvalue)
    return {"n": int(truth.size), "prediction_agreement": float(np.mean(ref == alt)),
            "only_reference_correct": only_reference, "only_other_correct": only_other,
            "accuracy_delta_other_minus_reference": (only_other - only_reference) / truth.size,
            "exact_mcnemar_p_two_sided": p_value, "method": "exact_mcnemar_binomial"}


def seed_mean_ci(values: Any, *, confidence: float = 0.95) -> dict[str, Any]:
    """Student-t CI of the mean over independent training seeds (few-shot sample draws)."""
    from scipy.stats import t
    _check_confidence(confidence)
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError("seed_mean_ci needs a nonempty 1-D array of finite values")
    mean = float(data.mean())
    if data.size == 1:
        return {"mean": mean, "std": None, "low": None, "high": None, "confidence": confidence,
                "n_seeds": 1, "method": "student_t_over_seeds"}
    std = float(data.std(ddof=1))
    half = float(t.ppf((1 + confidence) / 2, data.size - 1) * std / np.sqrt(data.size))
    return {"mean": mean, "std": std, "low": mean - half, "high": mean + half, "confidence": confidence,
            "n_seeds": int(data.size), "method": "student_t_over_seeds"}


def holm_bonferroni(p_values: Any) -> list[float]:
    """Holm step-down adjusted p-values (family-wise error control), in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("p-values must be a 1-D array in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    result = np.empty(m)
    result[order] = adjusted
    return result.tolist()
