"""Versioned classifier results and immutable validation-selection manifests."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ConfigurationError
from ..metrics import classification_metrics
from ..predictions import write_predictions
from .contracts import FeatureBundle, FeaturePartition, content_hash


def environment() -> dict[str, Any]:
    versions = {}
    for name in ("torch", "numpy", "scikit-learn", "sentence-transformers", "torchvision"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "head_device": "cpu"}


def write_run(directory: str | Path, run_id: str, partition: FeaturePartition, scores: np.ndarray,
              bundle: FeatureBundle, details: dict[str, Any]) -> dict[str, Any]:
    bundle.validate()
    partition.validate(len(bundle.text.class_names))
    if partition.split != "validation" or partition.identity != bundle.validation.identity:
        raise ConfigurationError("Week 2 output writer accepts this bundle's validation partition only")
    if not run_id or Path(run_id).name != run_id or "\\" in run_id:
        raise ConfigurationError("run_id must be a filename-safe basename")
    values = np.asarray(scores)
    if values.shape != (len(partition.sample_ids), len(bundle.text.class_names)) or not np.isfinite(values).all():
        raise ConfigurationError("Run scores must be finite and aligned with validation examples/classes")
    metrics = classification_metrics(partition.targets, values, list(bundle.text.class_names))
    predictions = metrics.pop("predictions")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    prediction_path = root / f"{run_id}.predictions.jsonl"
    artifact = write_predictions(prediction_path, partition.sample_ids, partition.targets, predictions,
                                 bundle.text.class_names, expected_metrics=metrics)
    result = {"schema_version": 2, "run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": bundle.metadata["dataset"], "data_kind": bundle.metadata["data_kind"],
              "split": "validation", "details": details, "input_identities": bundle.identities(),
              "metrics": metrics, "prediction_artifact": artifact, "environment": environment(),
              "warning": "Validation selection evidence only; synthetic inputs are not benchmark measurements."}
    (root / f"{run_id}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return result


def freeze_manifest(bundle: FeatureBundle, protocol: dict[str, Any], selected: dict[str, Any],
                    samples: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {"schema_version": 1, "split": "validation", "input_identities": bundle.identities(),
               "protocol": protocol, "protocol_sha256": content_hash(protocol),
               "selected": selected, "samples": samples}
    # Snapshot nested caller-owned objects so later mutations do not silently change a freeze.
    snapshot = json.loads(json.dumps(payload, allow_nan=False))
    manifest = {**snapshot, "sha256": content_hash(snapshot)}
    validate_frozen(manifest, bundle, protocol)
    return manifest


def validate_frozen(manifest: dict[str, Any], bundle: FeatureBundle, protocol: dict[str, Any]) -> None:
    payload = {key: value for key, value in manifest.items() if key != "sha256"}
    if manifest.get("sha256") != content_hash(payload) or manifest.get("schema_version") != 1:
        raise ConfigurationError("Freeze manifest digest or schema mismatch")
    if (manifest.get("split") != "validation" or manifest.get("protocol") != protocol
            or manifest.get("protocol_sha256") != content_hash(protocol)):
        raise ConfigurationError("Freeze manifest requires the unchanged validation protocol")
    if manifest.get("input_identities") != bundle.identities():
        raise ConfigurationError("Frozen feature/model/preprocessing/split/class/prompt identities changed")
    # Recompute sampling rather than trusting a self-consistent but different sample list.
    from .sampling import sample_k_shot
    expected = [sample_k_shot(bundle.train_pool, bundle.text.class_names, k, seed).as_dict()
                for k in protocol["k_values"] for seed in protocol["seeds"]]
    if manifest.get("samples") != expected:
        raise ConfigurationError("Frozen sampled training identities differ from the declared k/seeds")
    try:
        choices = manifest["selected"]
        if set(choices) != {str(k) for k in protocol["k_values"]}:
            raise ConfigurationError("Freeze must contain selected settings for every declared k")
        for chosen in choices.values():
            probe, init, mixture = (chosen[key] for key in ("linear_probe", "initialization", "logit_mix"))
            alpha = mixture["alpha"]
            endpoint = "zero_shot" if alpha == 0 else "linear_probe" if alpha == 1 else "interior_mixture"
            if (probe["C"] not in protocol["linear_probe"]["c_values"]
                    or init["learning_rate"] not in protocol["sgd"]["learning_rates"]
                    or init["lambda"] not in protocol["sgd"]["lambdas"]
                    or init["steps"] != protocol["sgd"]["steps"]
                    or alpha not in protocol["mixing"]["alpha_values"]
                    or mixture["beta"] not in protocol["mixing"]["beta_values"]
                    or mixture["endpoint"] != endpoint):
                raise ConfigurationError("Frozen settings differ from the declared grids or endpoint semantics")
    except (KeyError, TypeError) as exc:
        raise ConfigurationError(f"Incomplete frozen method settings: {exc}") from exc
