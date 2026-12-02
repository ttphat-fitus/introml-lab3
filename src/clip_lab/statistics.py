"""R19: bootstrap CIs and paired McNemar tests over per-example prediction artifacts.

Reads only result JSONs that reference `.predictions.jsonl` sidecars (written by `clip-eval fewshot`,
`clip-eval final` and the R05 reproduction). Aggregate-only historical results are reported as
"unavailable" and never reconstructed from a confusion matrix. Nothing here selects a model: these are
descriptive and inferential summaries of already-frozen test runs.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .config import ConfigurationError, repository_root
from .metrics import (bootstrap_ci, holm_bonferroni, mcnemar_test, metric_from_predictions,
                      paired_bootstrap_delta, seed_mean_ci)
from .predictions import pair_predictions, paired_data_status, read_predictions

DEFAULT_PROTOCOL = "configs/fewshot/protocol-v1.yaml"
# (reference arm, other arm): delta = other - reference.
FEWSHOT_COMPARISONS = (
    ("linear_probe", "text_init_sgd"),      # text-initialized head vs converged linear probe
    ("linear_probe", "logit_mix"),          # zero-shot/probe logit mixture vs linear probe
    ("random_init_sgd", "text_init_sgd"),   # isolates initialization: same optimizer, budget and settings
    ("zero_shot", "linear_probe"),
    ("zero_shot", "text_init_sgd"),
    ("zero_shot", "random_init_sgd"),
    ("zero_shot", "logit_mix"),
)
R05_REFERENCE_ARM = "openai_official"


def _settings(n_resamples: int, confidence: float, seed: int, alpha: float) -> dict[str, Any]:
    if not 0 < alpha < 1:
        raise ConfigurationError("alpha must be in (0, 1)")
    return {"n_resamples": n_resamples, "confidence": confidence, "bootstrap_seed": seed, "alpha": alpha,
            "interval": "percentile bootstrap over test examples (sample uncertainty, one fitted model)",
            "paired_interval": "paired percentile bootstrap of metric(other) - metric(reference), shared resamples",
            "test": "exact two-sided McNemar (binomial on discordant pairs of top-1 correctness)",
            "multiple_comparisons": "Holm-Bonferroni within each output table (per dataset for few-shot)",
            "seed_interval": "Student-t CI of the mean over few-shot seeds (training-sample variation)"}


def _primary_metrics(protocol_path: str | Path) -> dict[str, str]:
    from .fewshot.selection import load_protocol
    return dict(load_protocol(protocol_path)["primary_metrics"])


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _compare(pair: dict[str, Any], metric: str, n_resamples: int, confidence: float, seed: int) -> dict[str, Any]:
    truth, ref, alt = pair["y_true"], pair["left_predictions"], pair["right_predictions"]
    delta = paired_bootstrap_delta(truth, ref, alt, metric=metric, n_resamples=n_resamples,
                                   confidence=confidence, seed=seed)
    test = mcnemar_test(truth, ref, alt)
    return {"metric": metric, "n": test["n"],
            "reference_value": metric_from_predictions(truth, ref, metric),
            "other_value": metric_from_predictions(truth, alt, metric),
            "delta": delta["delta_other_minus_reference"], "delta_low": delta["low"], "delta_high": delta["high"],
            "only_reference_correct": test["only_reference_correct"],
            "only_other_correct": test["only_other_correct"],
            "prediction_agreement": test["prediction_agreement"],
            "mcnemar_p": test["exact_mcnemar_p_two_sided"]}


def _add_holm(rows: list[dict[str, Any]], alpha: float) -> None:
    tested = [row for row in rows if row.get("mcnemar_p") not in (None, "")]
    if not tested:
        return
    for row, adjusted in zip(tested, holm_bonferroni([row["mcnemar_p"] for row in tested])):
        row["mcnemar_p_holm"] = adjusted
        row["significant_holm"] = bool(adjusted < alpha)


# --- few-shot (R20 outputs) ------------------------------------------------------------------------------------

def _fewshot_records(test_dir: Path) -> dict[tuple[str, int, int | None], dict[str, Any]]:
    records = {}
    for path in sorted(test_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        try:
            key = (record["arm"], int(record["k"]), record["seed"])
            if record["split"] != "test":
                raise ConfigurationError(f"{path} is not a test-split result")
        except KeyError as exc:
            raise ConfigurationError(f"{path} is not a few-shot result: missing {exc}") from exc
        if key in records:
            raise ConfigurationError(f"Duplicate few-shot result for {key} in {test_dir}")
        records[key] = record
    return records


def fewshot_statistics(results_dir: str | Path = "outputs/metrics/fewshot", *, datasets: Sequence[str] | None = None,
                       protocol_path: str | Path = DEFAULT_PROTOCOL, n_resamples: int = 10_000,
                       confidence: float = 0.95, seed: int = 0, alpha: float = 0.05,
                       output_dir: str | Path | None = None) -> dict[str, Path]:
    """Per-row CIs, per-seed paired tests and seed-level summaries for the frozen few-shot test grid."""
    root = Path(results_dir)
    root = root if root.is_absolute() else repository_root() / root
    out = Path(output_dir) if output_dir is not None else root
    settings = _settings(n_resamples, confidence, seed, alpha)
    metrics = _primary_metrics(protocol_path)
    names = list(datasets) if datasets else [name for name in metrics if (root / name / "test").is_dir()]
    if not names:
        raise ConfigurationError(f"No few-shot test results under {root}")
    row_stats, seed_rows, summary = [], [], []
    for dataset in names:
        test_dir = root / dataset / "test"
        if dataset not in metrics:
            raise ConfigurationError(f"{dataset} has no primary metric in the protocol")
        if not test_dir.is_dir():
            raise ConfigurationError(f"Missing {test_dir}")
        metric = metrics[dataset]
        records = _fewshot_records(test_dir)
        for (arm, k, run_seed), record in sorted(records.items(), key=lambda item: (item[0][1], str(item[0][2]), item[0][0])):
            rows, _ = read_predictions(record, test_dir)
            truth = np.asarray([row["y_true"] for row in rows])
            predicted = np.asarray([row["y_pred"] for row in rows])
            ci = bootstrap_ci(truth, predicted, metric=metric, n_resamples=n_resamples, confidence=confidence, seed=seed)
            row_stats.append({"dataset": dataset, "arm": arm, "k": k, "seed": "" if run_seed is None else run_seed,
                              "metric": metric, "value": ci["point"], "low": ci["low"], "high": ci["high"],
                              "n": ci["n"]})
        dataset_rows = []
        ks = sorted({k for _, k, _ in records if k > 0})
        seeds = sorted({s for _, k, s in records if k > 0 and s is not None})
        zero = records.get(("zero_shot", 0, None))
        for k in ks:
            for reference, other in FEWSHOT_COMPARISONS:
                for run_seed in seeds:
                    left = zero if reference == "zero_shot" else records.get((reference, k, run_seed))
                    right = records.get((other, k, run_seed))
                    if left is None or right is None:
                        continue
                    stats = _compare(pair_predictions(left, right, test_dir, test_dir), metric, n_resamples, confidence, seed)
                    dataset_rows.append({"dataset": dataset, "k": k, "seed": run_seed, "reference": reference,
                                         "other": other, **stats})
        _add_holm(dataset_rows, alpha)
        seed_rows.extend(dataset_rows)
        groups: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
        for row in dataset_rows:
            groups.setdefault((row["k"], row["reference"], row["other"]), []).append(row)
        for (k, reference, other), items in groups.items():
            deltas = seed_mean_ci([row["delta"] for row in items], confidence=confidence)
            summary.append({"dataset": dataset, "k": k, "reference": reference, "other": other, "metric": metric,
                            "n_seeds": len(items),
                            "mean_reference": float(np.mean([row["reference_value"] for row in items])),
                            "mean_other": float(np.mean([row["other_value"] for row in items])),
                            "mean_delta": deltas["mean"], "delta_seed_std": deltas["std"],
                            "delta_seed_ci_low": deltas["low"], "delta_seed_ci_high": deltas["high"],
                            "seeds_other_better": sum(row["delta"] > 0 for row in items),
                            "seeds_significant_holm": sum(row["significant_holm"] for row in items),
                            "seeds_significant_other_better": sum(row["significant_holm"] and row["delta"] > 0
                                                                  for row in items)})
        for arm in sorted({arm for arm, k, _ in records if k > 0}):
            for k in ks:
                values = [r["value"] for r in row_stats if r["dataset"] == dataset and r["arm"] == arm and r["k"] == k]
                if values:
                    ci = seed_mean_ci(values, confidence=confidence)
                    summary.append({"dataset": dataset, "k": k, "reference": "", "other": arm, "metric": metric,
                                    "n_seeds": ci["n_seeds"], "mean_other": ci["mean"], "other_seed_std": ci["std"],
                                    "other_seed_ci_low": ci["low"], "other_seed_ci_high": ci["high"]})
    paths = {"rows": _write_csv(out / "fewshot-stats-rows.csv", row_stats),
             "per_seed": _write_csv(out / "fewshot-stats-per-seed.csv", seed_rows),
             "summary": _write_csv(out / "fewshot-stats-summary.csv", summary)}
    _write_config(out / "fewshot-stats-config.json", settings, {"datasets": names, "primary_metrics": metrics,
                                                                 "comparisons": FEWSHOT_COMPARISONS})
    paths["config"] = out / "fewshot-stats-config.json"
    return paths


# --- R21 ablation of the few-shot improvement --------------------------------------------------------------------

# (component removed, full arm, ablated arm, source of the ablated arm). Source None = the R20 grid itself;
# otherwise the name of a variant directory passed as `variants` (a rerun of the grid under one changed setting).
# delta = ablated - full: negative means the removed component helped.
ABLATIONS = (
    ("text_initialization", "text_init_sgd", "random_init_sgd", None),
    ("mixing_to_few_shot_only", "logit_mix", "linear_probe", None),
    ("mixing_to_zero_shot_only", "logit_mix", "zero_shot", None),
    ("alpha_selection", "logit_mix", "logit_mix", "fixed_alpha"),
    ("starting_prompt", "zero_shot", "zero_shot", "single_prompt"),
    ("starting_prompt", "text_init_sgd", "text_init_sgd", "single_prompt"),
    ("starting_prompt", "logit_mix", "logit_mix", "single_prompt"),
    ("starting_prompt_control", "linear_probe", "linear_probe", "single_prompt"),   # must be identical
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else repository_root() / value


def _sensitivity_rows(full_root: Path, dataset: str) -> list[dict[str, Any]]:
    """alpha x beta validation grid of the full method (seed-mean primary metric), from R20 selection."""
    path = full_root / dataset / "selection" / "selection.json"
    if not path.is_file():
        return []
    selection = json.loads(path.read_text(encoding="utf-8"))
    metric = selection["primary_metric"]
    rows = []
    for k, entry in sorted(selection["by_k"].items(), key=lambda item: int(item[0])):
        chosen = entry["selected"]["logit_mix"]["settings"]
        for candidate in entry["candidates"]["logit_mix"]:
            values = [row["metrics"][metric] for row in candidate["rows"]]
            if not values:
                continue
            settings = candidate["settings"]
            rows.append({"dataset": dataset, "k": int(k), "alpha": settings["alpha"], "beta": settings["beta"],
                         "metric": metric, "validation_mean": float(np.mean(values)),
                         "validation_seed_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                         "selected": settings == chosen})
    return rows


def _pct(value: Any) -> str:
    return "" if value in (None, "") else f"{100 * float(value):.2f}"


def _ablation_markdown(summary: list[dict[str, Any]], sensitivity: list[dict[str, Any]],
                       notes: list[str], confidence: float) -> str:
    level = f"{100 * confidence:g}%"
    lines = ["# R21 ablation of the few-shot improvement", "",
             "Primary metric per dataset (CIFAR-10, CUB-200: top-1 accuracy; Oxford-IIIT Pet: mean per-class "
             "accuracy), in %, mean ± std over the 5 few-shot seeds on the official test split. "
             "Δ = ablated − full (negative means the removed component helps); "
             f"{level} CI is a Student-t interval over seeds. "
             "\"better\" = seeds where the full method beats the ablation; \"sig.\" = seeds whose exact "
             "McNemar test is significant after Holm correction within the dataset.", ""]
    for note in notes:
        lines.append(f"> {note}")
    if notes:
        lines.append("")
    for dataset in dict.fromkeys(row["dataset"] for row in summary):
        lines += [f"## {dataset}", "",
                  "| Removed component | Full arm | Ablated arm | k | Full | Ablated | Δ | "
                  f"{level} CI of Δ | better | sig. |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for row in (r for r in summary if r["dataset"] == dataset):
            full = f"{_pct(row['mean_full'])} ± {_pct(row['full_seed_std']) or '0.00'}"
            ablated = f"{_pct(row['mean_ablated'])} ± {_pct(row['ablated_seed_std']) or '0.00'}"
            ci = "" if row["delta_seed_ci_low"] is None else \
                f"[{_pct(row['delta_seed_ci_low'])}, {_pct(row['delta_seed_ci_high'])}]"
            lines.append(f"| {row['component']} | {row['full_arm']} | {row['ablated_arm']} ({row['ablated_source']}) "
                         f"| {row['k']} | {full} | {ablated} | {100 * row['mean_delta']:+.2f} | {ci} "
                         f"| {row['seeds_full_better']}/{row['n_seeds']} "
                         f"| {row['seeds_significant_holm']}/{row['n_seeds']} |")
        lines.append("")
    if sensitivity:
        lines += ["## Validation sensitivity of logit mixing (α × β)", "",
                  "Seed-mean primary metric (%) on the validation partition from the R20 selection run; "
                  "**bold** = the setting selected for that k. These numbers are selection evidence, not test results.",
                  ""]
        for dataset in dict.fromkeys(row["dataset"] for row in sensitivity):
            items = [row for row in sensitivity if row["dataset"] == dataset]
            betas = list(dict.fromkeys(row["beta"] for row in items))
            lines += [f"### {dataset}", "", "| k | α | " + " | ".join(f"β={b:g}" for b in betas) + " |",
                      "|---|---|" + "---|" * len(betas)]
            for k in dict.fromkeys(row["k"] for row in items):
                for alpha in dict.fromkeys(row["alpha"] for row in items if row["k"] == k):
                    cells = []
                    for beta in betas:
                        match = next((r for r in items if r["k"] == k and r["alpha"] == alpha and r["beta"] == beta), None)
                        text = "" if match is None else _pct(match["validation_mean"])
                        cells.append(f"**{text}**" if match and match["selected"] else text)
                    lines.append(f"| {k} | {alpha:g} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def ablation_statistics(full_dir: str | Path = "outputs/metrics/fewshot",
                        variants: dict[str, str | Path] | None = None, *, datasets: Sequence[str] | None = None,
                        protocol_path: str | Path = DEFAULT_PROTOCOL, n_resamples: int = 10_000,
                        confidence: float = 0.95, seed: int = 0, alpha: float = 0.05,
                        output_dir: str | Path = "outputs/metrics/ablation") -> dict[str, Path]:
    """R21: remove one component of the few-shot improvement at a time and compare to the full method.

    Every comparison is paired per (dataset, k, seed) on the same test examples; for zero-shot (k=0, no seed)
    the full and ablated rows are single runs. Variants whose directory is missing are skipped and noted.
    """
    full_root = _resolve(full_dir)
    out = _resolve(output_dir)
    settings = _settings(n_resamples, confidence, seed, alpha)
    metrics = _primary_metrics(protocol_path)
    variant_roots = {name: _resolve(path) for name, path in (variants or {}).items()}
    unknown = set(variant_roots) - {source for *_, source in ABLATIONS if source}
    if unknown:
        raise ConfigurationError(f"Unknown ablation variants {sorted(unknown)}; expected names used in ABLATIONS")
    names = list(datasets) if datasets else [name for name in metrics if (full_root / name / "test").is_dir()]
    if not names:
        raise ConfigurationError(f"No few-shot test results under {full_root}")
    notes: list[str] = []
    missing = sorted({source for *_, source in ABLATIONS if source and source not in variant_roots})
    for source in missing:
        notes.append(f"Variant `{source}` was not given; its ablations are skipped.")
    for source, root in variant_roots.items():
        if not root.is_dir():
            notes.append(f"Variant `{source}` has no results at {root}; its ablations are skipped.")
    seed_rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    sensitivity: list[dict[str, Any]] = []
    for dataset in names:
        if dataset not in metrics:
            raise ConfigurationError(f"{dataset} has no primary metric in the protocol")
        full_test = full_root / dataset / "test"
        if not full_test.is_dir():
            raise ConfigurationError(f"Missing {full_test}")
        metric = metrics[dataset]
        full = _fewshot_records(full_test)
        sources: dict[str | None, tuple[Path, dict]] = {None: (full_test, full)}
        for source, root in variant_roots.items():
            test_dir = root / dataset / "test"
            if test_dir.is_dir():
                sources[source] = (test_dir, _fewshot_records(test_dir))
            elif root.is_dir():
                notes.append(f"Variant `{source}` has no {dataset} results; skipped for {dataset}.")
        dataset_rows = []
        for component, full_arm, ablated_arm, source in ABLATIONS:
            if source not in sources:
                continue
            ablated_dir, ablated = sources[source]
            for (arm, k, run_seed), left in sorted(full.items(), key=lambda item: (item[0][1], str(item[0][2]))):
                if arm != full_arm:
                    continue
                right = ablated.get((ablated_arm, 0, None) if ablated_arm == "zero_shot" else (ablated_arm, k, run_seed))
                if right is None:
                    continue
                stats = _compare(pair_predictions(left, right, full_test, ablated_dir), metric,
                                 n_resamples, confidence, seed)
                renamed = {"full_value": stats.pop("reference_value"), "ablated_value": stats.pop("other_value"),
                           "only_full_correct": stats.pop("only_reference_correct"),
                           "only_ablated_correct": stats.pop("only_other_correct")}
                dataset_rows.append({"dataset": dataset, "component": component, "full_arm": full_arm,
                                     "ablated_arm": ablated_arm, "ablated_source": source or "r20",
                                     "k": k, "seed": "" if run_seed is None else run_seed, **renamed, **stats})
        # The prompt-independent linear-probe control is a sanity check, not a hypothesis: own Holm family.
        _add_holm([row for row in dataset_rows if row["component"] != "starting_prompt_control"], alpha)
        _add_holm([row for row in dataset_rows if row["component"] == "starting_prompt_control"], alpha)
        seed_rows.extend(dataset_rows)
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for row in dataset_rows:
            groups.setdefault((row["component"], row["full_arm"], row["ablated_arm"], row["ablated_source"],
                               row["k"]), []).append(row)
        for (component, full_arm, ablated_arm, source, k), items in groups.items():
            deltas = seed_mean_ci([row["delta"] for row in items], confidence=confidence)
            full_values = seed_mean_ci([row["full_value"] for row in items], confidence=confidence)
            ablated_values = seed_mean_ci([row["ablated_value"] for row in items], confidence=confidence)
            summary.append({"dataset": dataset, "component": component, "full_arm": full_arm,
                            "ablated_arm": ablated_arm, "ablated_source": source, "k": k, "metric": metric,
                            "n_seeds": len(items),
                            "mean_full": full_values["mean"], "full_seed_std": full_values["std"],
                            "mean_ablated": ablated_values["mean"], "ablated_seed_std": ablated_values["std"],
                            "mean_delta": deltas["mean"], "delta_seed_std": deltas["std"],
                            "delta_seed_ci_low": deltas["low"], "delta_seed_ci_high": deltas["high"],
                            "seeds_full_better": sum(row["delta"] < 0 for row in items),
                            "seeds_significant_holm": sum(row["significant_holm"] for row in items),
                            "seeds_significant_full_better": sum(row["significant_holm"] and row["delta"] < 0
                                                                 for row in items),
                            "min_prediction_agreement": min(row["prediction_agreement"] for row in items)})
        sensitivity.extend(_sensitivity_rows(full_root, dataset))
    if not summary:
        raise ConfigurationError("No ablation pairs found: check the full and variant result directories")
    order = {(component, full_arm, ablated_arm): index for index, (component, full_arm, ablated_arm, _)
             in enumerate(ABLATIONS)}
    summary.sort(key=lambda r: (names.index(r["dataset"]), order[(r["component"], r["full_arm"], r["ablated_arm"])],
                                r["k"]))
    paths = {"per_seed": _write_csv(out / "ablation-per-seed.csv", seed_rows),
             "summary": _write_csv(out / "ablation-summary.csv", summary),
             "table": out / "ablation-table.md", "config": out / "ablation-config.json"}
    paths["table"].write_text(_ablation_markdown(summary, sensitivity, list(dict.fromkeys(notes)), confidence),
                              encoding="utf-8")
    _write_config(paths["config"], settings,
                  {"full_dir": str(full_dir), "variants": {name: str(path) for name, path in (variants or {}).items()},
                   "datasets": names, "primary_metrics": metrics, "ablations": ABLATIONS,
                   "delta": "ablated - full (negative means the removed component helps)",
                   "notes": list(dict.fromkeys(notes))})
    return paths


# --- prompt studies (clip-eval final, R05)---------------------------------------------------------------------

def _prompt_pairs(result: dict[str, Any]) -> list[tuple[str, dict[str, Any], str, dict[str, Any]]]:
    if "arms" in result:   # R05 reproduction: every arm with predictions vs the official OpenAI arm
        arms = result["arms"]
        if R05_REFERENCE_ARM not in arms:
            raise ConfigurationError(f"R05 result lacks the {R05_REFERENCE_ARM} arm")
        return [(R05_REFERENCE_ARM, arms[R05_REFERENCE_ARM], name, arm) for name, arm in arms.items()
                if name != R05_REFERENCE_ARM and arm.get("prediction_artifact")]
    if "baseline" in result and "selected" in result:   # clip-eval final

        def label(run: dict[str, Any], fallback: str) -> str:
            prompt = run.get("prompt")
            return str(prompt.get("id") or prompt.get("strategy_id") or fallback) if isinstance(prompt, dict) else fallback
        return [(label(result["baseline"], "baseline"), result["baseline"],
                 label(result["selected"], "selected"), result["selected"])]
    raise ConfigurationError("Unsupported result file: expected clip-eval final or R05 reproduction output")


def prompt_statistics(result_paths: Iterable[str | Path], *, output: str | Path = "outputs/metrics/prompt-stats.csv",
                      protocol_path: str | Path = DEFAULT_PROTOCOL, n_resamples: int = 10_000,
                      confidence: float = 0.95, seed: int = 0, alpha: float = 0.05) -> Path:
    """Paired comparisons for prompt studies; aggregate-only results are listed as unavailable."""
    settings = _settings(n_resamples, confidence, seed, alpha)
    metrics = _primary_metrics(protocol_path)
    paths = [Path(item) for item in result_paths]
    rows = []
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        dataset = result["dataset"]["id"] if isinstance(result.get("dataset"), dict) else result.get("dataset")
        metric = metrics.get(dataset, "top1_accuracy")
        for reference, left, other, right in _prompt_pairs(result):
            row = {"dataset": dataset, "source_result": path.name, "reference": reference, "other": other,
                   "metric": metric}
            status = [paired_data_status(left), paired_data_status(right)]
            if all(value == "available" for value in status):
                pair = pair_predictions(left, right, path.parent, path.parent)
                row.update(_compare(pair, metric, n_resamples, confidence, seed))
                for side, values in (("reference", pair["left_predictions"]), ("other", pair["right_predictions"])):
                    ci = bootstrap_ci(pair["y_true"], values, metric=metric, n_resamples=n_resamples,
                                      confidence=confidence, seed=seed)
                    row[f"{side}_low"], row[f"{side}_high"] = ci["low"], ci["high"]
                row["paired_data_status"] = "available"
            else:
                row["paired_data_status"] = next(value for value in status if value != "available")
            rows.append(row)
    if not rows:
        raise ConfigurationError("No prompt comparisons found")
    _add_holm(rows, alpha)
    target = Path(output)
    target = target if target.is_absolute() else repository_root() / target
    _write_csv(target, rows)
    _write_config(target.with_suffix(".config.json"), settings,
                  {"results": [str(path) for path in paths]})
    return target


def _write_config(path: Path, settings: dict[str, Any], extra: dict[str, Any]) -> None:
    payload = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(), **settings, **extra}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=list) + "\n", encoding="utf-8")
