"""Validation-only method selection, with all declared seeds retained."""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ConfigurationError, load_yaml
from ..metrics import classification_metrics
from .artifacts import freeze_manifest, write_run
from .classifiers import FitError, LinearHead, fit_linear_probe, fit_sgd, mix_logits
from .contracts import FEATURE_SPACE, FeatureBundle, content_hash
from .sampling import sample_k_shot

METRICS = ("top1_accuracy", "mean_per_class_accuracy", "macro_f1")


def load_protocol(path: str | Path = "configs/fewshot/protocol-v1.yaml") -> dict[str, Any]:
    value = load_yaml(path)
    value.pop("_config_path", None)
    return value


def validate_protocol(protocol: dict[str, Any], bundle: FeatureBundle) -> None:
    bundle.validate()
    try:
        if (protocol["schema_version"] != 1 or protocol["selection"]["split"] != "validation"
                or protocol["feature_space"] != FEATURE_SPACE or protocol["model"] != bundle.text.model
                or protocol["split_seed"] != bundle.metadata["split_seed"]
                or protocol["validation_fraction"] != bundle.metadata["validation_fraction"]):
            raise ConfigurationError("Protocol model, feature space or validation split identity mismatch")
        dataset = bundle.metadata["dataset"]
        if protocol["primary_metrics"][dataset] not in METRICS:
            raise ConfigurationError("Unknown primary metric")
        for name in ("k_values", "seeds"):
            values = protocol[name]
            minimum = 1 if name == "k_values" else 0
            if not values or len(set(values)) != len(values) or any(type(x) is not int or x < minimum for x in values):
                raise ConfigurationError(f"Invalid declared {name}")
        if bundle.metadata["data_kind"] == "benchmark":
            if protocol["k_values"] != [1, 2, 4, 8, 16] or protocol["seeds"] != [0, 1, 2, 3, 4]:
                raise ConfigurationError("Benchmark protocol requires all five k values and seeds")
            prompt = protocol["starting_prompts"][dataset]
            if not prompt.get("strategy_id"):
                raise ConfigurationError(f"{dataset} requires a versioned starting prompt from R12")
            if prompt["strategy_id"] != bundle.text.prompt["strategy_id"]:
                raise ConfigurationError("Cache starting prompt differs from the protocol")
        selection = protocol["selection"]
        if (selection["aggregation"] != "unweighted_seed_mean"
                or selection["initialization_aggregation"] != "unweighted_seed_arm_mean"
                or selection["tie_breakers"] != ["macro_f1", "canonical_grid_order"]
                or protocol["canonical_grid_order"] != "listed_order_outer_to_inner"):
            raise ConfigurationError("Unsupported selection or tie-breaking rule")
        sgd = protocol["sgd"]
        if (sgd["device"] != "cpu" or sgd["dtype"] != "float64" or sgd["momentum"] != 0
                or sgd["regularize_bias"] or not sgd["fit_intercept"] or sgd["steps"] != 200):
            raise ConfigurationError("Protocol requires the declared matched 200-update CPU float64 SGD")
        probe = protocol["linear_probe"]
        if probe["solver"] != "lbfgs" or not probe["fit_intercept"]:
            raise ConfigurationError("Reference probe requires L-BFGS with intercept")
        if probe["tolerance"] <= 0 or probe["max_iterations"] < 1:
            raise ConfigurationError("Invalid reference solver settings")
        grids = [(probe["c_values"], lambda v: v > 0),
                 (sgd["learning_rates"], lambda v: v > 0), (sgd["lambdas"], lambda v: v >= 0),
                 (protocol["mixing"]["alpha_values"], lambda v: 0 <= v <= 1),
                 (protocol["mixing"]["beta_values"], lambda v: v > 0)]
        for values, valid in grids:
            if not values or len(set(values)) != len(values) or any(not np.isfinite(v) or not valid(v) for v in values):
                raise ConfigurationError("Invalid or duplicate hyperparameter grid values")
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid few-shot protocol: {exc}") from exc


def choose_candidate(candidates: list[dict[str, Any]], seeds: list[int], primary_metric: str,
                     *, arms: tuple[str, ...] = ("linear_probe",)) -> dict[str, Any]:
    """Pool all seed/arm pairs; ties preserve the input's canonical grid order."""
    expected = {(seed, arm) for seed in seeds for arm in arms}
    eligible = []
    for index, candidate in enumerate(candidates):
        rows = candidate["rows"]
        if any(row.get("split") != "validation" for row in rows):
            raise ConfigurationError("Hyperparameter selection rejects non-validation result inputs")
        keys = [(row["seed"], row["method"]) for row in rows]
        if candidate.get("errors") or len(keys) != len(expected) or set(keys) != expected:
            continue
        metrics = {key: float(np.mean([row["metrics"][key] for row in rows])) for key in METRICS}
        if not all(np.isfinite(list(row["metrics"].values())).all() for row in rows):
            continue
        eligible.append(({"settings": candidate["settings"], "metrics": metrics, "candidate_index": index},
                         (metrics[primary_metric], metrics["macro_f1"], -index)))
    if not eligible:
        raise FitError("No candidate completed all required validation seed/arm pairs")
    return max(eligible, key=lambda item: item[1])[0]


def run_validation(bundle: FeatureBundle, protocol: dict[str, Any],
                   output_dir: str | Path | None = None) -> dict[str, Any]:
    """Fit on train_pool, select on validation, and export a freeze for R18.

    Test features/metrics are not arguments. Deterministic synthetic bundles can
    exercise this API; data_kind remains explicit in every result and summary.
    """
    protocol = copy.deepcopy(protocol)
    validate_protocol(protocol, bundle)
    primary = protocol["primary_metrics"][bundle.metadata["dataset"]]
    root = Path(output_dir) if output_dir is not None else None
    if root is not None and root.exists() and any(root.iterdir()):
        raise ConfigurationError("Validation output directory must be empty; preserve each run's evidence")
    count = 0
    sample_records = []
    selected_settings = {}
    result: dict[str, Any] = {"schema_version": 1, "dataset": bundle.metadata["dataset"],
                              "data_kind": bundle.metadata["data_kind"], "split": "validation",
                              "protocol_sha256": content_hash(protocol), "primary_metric": primary,
                              "input_identities": bundle.identities(), "by_k": {}}

    def measure(scores: np.ndarray, details: dict, *, seed: int | None = None) -> dict:
        nonlocal count
        count += 1
        run_id = f"validation_{count:05d}_{details['method']}"
        if root is not None:
            record = write_run(root, run_id, bundle.validation, scores, bundle, details)
            metrics = record["metrics"]
        else:
            metrics = classification_metrics(bundle.validation.targets, scores, list(bundle.text.class_names))
        return {"split": "validation", "seed": seed, "method": details["method"],
                "metrics": {key: metrics[key] for key in METRICS}, "run_id": run_id}

    cosines = bundle.validation.features.astype(np.float64) @ bundle.text.weights.astype(np.float64).T
    result["zero_shot"] = measure(cosines, {"method": "zero_shot", "text_identity": bundle.text.identity})
    for k in protocol["k_values"]:
        samples = {seed: sample_k_shot(bundle.train_pool, bundle.text.class_names, k, seed)
                   for seed in protocol["seeds"]}
        sample_records.extend(sample.as_dict() for sample in samples.values())
        probe_candidates, heads = [], []
        for c in protocol["linear_probe"]["c_values"]:
            candidate: dict[str, Any] = {"settings": {"C": c}, "rows": [], "errors": []}
            fitted: dict[int, LinearHead] = {}
            for seed, sample in samples.items():
                try:
                    head = fit_linear_probe(bundle.train_pool, sample, bundle.text.class_names, c=c,
                                            tolerance=protocol["linear_probe"]["tolerance"],
                                            max_iterations=protocol["linear_probe"]["max_iterations"])
                    fitted[seed] = head
                    candidate["rows"].append(measure(head.scores(bundle.validation.features),
                        {"method": "linear_probe", "k": k, "seed": seed, "sample": sample.as_dict(),
                         "classifier": head.record()}, seed=seed))
                except FitError as exc:
                    candidate["errors"].append({"seed": seed, "error": str(exc)})
            probe_candidates.append(candidate)
            heads.append(fitted)
        probe_choice = choose_candidate(probe_candidates, protocol["seeds"], primary)
        chosen_heads = heads[probe_choice["candidate_index"]]

        init_candidates = []
        for lr, penalty in itertools.product(protocol["sgd"]["learning_rates"], protocol["sgd"]["lambdas"]):
            candidate = {"settings": {"learning_rate": lr, "lambda": penalty, "steps": protocol["sgd"]["steps"]},
                         "rows": [], "errors": []}
            for seed, sample in samples.items():
                for arm in ("random", "text"):
                    try:
                        head = fit_sgd(bundle.train_pool, sample, bundle.text, initialization=arm,
                                       learning_rate=lr, regularization=penalty, steps=protocol["sgd"]["steps"])
                        if arm == "text":
                            head_info = head.record()
                            initial = measure(cosines, {"method": "text_init_zero_update", "k": k,
                                "seed": seed, "sample": sample.as_dict(), "classifier": head_info}, seed=seed)
                            head_info["diagnostics"]["zero_update_run_id"] = initial["run_id"]
                        else:
                            head_info = head.record()
                        candidate["rows"].append(measure(head.scores(bundle.validation.features),
                            {"method": head.method, "k": k, "seed": seed, "sample": sample.as_dict(),
                             "classifier": head_info}, seed=seed))
                    except FitError as exc:
                        candidate["errors"].append({"seed": seed, "arm": arm, "error": str(exc)})
            init_candidates.append(candidate)
        init_choice = choose_candidate(init_candidates, protocol["seeds"], primary,
                                       arms=("random_init_sgd", "text_init_sgd"))
        init_rows = init_candidates[init_choice["candidate_index"]]["rows"]
        init_choice["arm_metrics"] = {arm: {key: float(np.mean([row["metrics"][key] for row in init_rows
            if row["method"] == arm])) for key in METRICS} for arm in ("random_init_sgd", "text_init_sgd")}

        mix_candidates = []
        for alpha, beta in itertools.product(protocol["mixing"]["alpha_values"], protocol["mixing"]["beta_values"]):
            candidate = {"settings": {"alpha": alpha, "beta": beta}, "rows": [], "errors": []}
            for seed, sample in samples.items():
                head = chosen_heads[seed]
                scores = mix_logits(cosines, head.scores(bundle.validation.features), alpha=alpha, beta=beta)
                candidate["rows"].append(measure(scores, {"method": "logit_mix", "k": k, "seed": seed,
                    "alpha": alpha, "beta": beta, "sample": sample.as_dict(),
                    "text_identity": bundle.text.identity, "linear_probe_identity": head.identity}, seed=seed))
            mix_candidates.append(candidate)
        mix_choice = choose_candidate(mix_candidates, protocol["seeds"], primary, arms=("logit_mix",))
        alpha = mix_choice["settings"]["alpha"]
        mix_choice["endpoint"] = "zero_shot" if alpha == 0 else "linear_probe" if alpha == 1 else "interior_mixture"
        result["by_k"][str(k)] = {"selected": {"linear_probe": probe_choice, "initialization": init_choice,
                                              "logit_mix": mix_choice},
                                  "candidates": {"linear_probe": probe_candidates,
                                                 "initialization": init_candidates, "logit_mix": mix_candidates}}
        selected_settings[str(k)] = {"linear_probe": probe_choice["settings"],
                                    "initialization": init_choice["settings"],
                                    "logit_mix": {**mix_choice["settings"], "endpoint": mix_choice["endpoint"]}}
    result["freeze"] = freeze_manifest(bundle, protocol, selected_settings, sample_records)
    if root is not None:
        (root / "selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        (root / "freeze.json").write_text(json.dumps(result["freeze"], indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return result
