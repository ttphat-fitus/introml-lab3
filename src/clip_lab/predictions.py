"""Per-example classification evidence for paired evaluation and historical reads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import ConfigurationError
from .fewshot.contracts import content_hash
from .metrics import classification_metrics


class PairedDataUnavailable(ConfigurationError):
    """An aggregate-only historical result cannot supply paired outcomes."""


def prediction_records(sample_ids: Sequence[str], targets: Sequence[int], predictions: Sequence[int],
                       class_names: Sequence[str]) -> list[dict[str, Any]]:
    ids = list(sample_ids)
    truth, predicted = np.asarray(targets), np.asarray(predictions)
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(x, str) and x.strip() for x in ids):
        raise ConfigurationError("Prediction sample IDs must be unique nonempty strings")
    if len(class_names) < 2 or len(set(class_names)) != len(class_names):
        raise ConfigurationError("Predictions require an ordered list of unique classes")
    for name, values in (("targets", truth), ("predictions", predicted)):
        if values.shape != (len(ids),) or values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= len(class_names)):
            raise ConfigurationError(f"Prediction {name} must be aligned integer labels in the class range")
    return [{"sample_id": item, "y_true": int(y), "y_pred": int(p)} for item, y, p in zip(ids, truth, predicted)]


def _population(records: list[dict], class_names: Sequence[str]) -> str:
    return content_hash({"class_names": list(class_names), "truth": sorted(
        [(row["sample_id"], row["y_true"]) for row in records])})


def write_predictions(path: str | Path, sample_ids: Sequence[str], targets: Sequence[int],
                      predictions: Sequence[int], class_names: Sequence[str], *,
                      expected_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    records = prediction_records(sample_ids, targets, predictions, class_names)
    scores = np.eye(len(class_names))[np.asarray(predictions, dtype=np.int64)]
    measured = classification_metrics(np.asarray(targets), scores, list(class_names))
    if expected_metrics:
        for key in ("top1_accuracy", "mean_per_class_accuracy", "macro_f1"):
            if key in expected_metrics and not np.isclose(expected_metrics[key], measured[key], atol=1e-12, rtol=0):
                raise ConfigurationError(f"Prediction artifact does not reproduce {key}")
        if "confusion_matrix" in expected_metrics and expected_metrics["confusion_matrix"] != measured["confusion_matrix"]:
            raise ConfigurationError("Prediction artifact does not reproduce the confusion matrix")
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records).encode()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    return {"schema_version": 1, "path": output.name, "count": len(records),
            "class_names": list(class_names), "content_sha256": hashlib.sha256(payload).hexdigest(),
            "population_sha256": _population(records, class_names),
            "order_sha256": content_hash([row["sample_id"] for row in records])}


def paired_data_status(result: dict[str, Any]) -> str:
    return "available" if result.get("prediction_artifact") else "unavailable: historical aggregate-only result"


def read_predictions(result: dict[str, Any], directory: str | Path) -> tuple[list[dict], tuple[str, ...]]:
    artifact = result.get("prediction_artifact")
    if not artifact:
        raise PairedDataUnavailable("Paired data unavailable: aggregate-only result; do not reconstruct predictions from a confusion matrix")
    root = Path(directory).resolve()
    try:
        ref = artifact["path"]
        path = root / ref
        if Path(ref).is_absolute() or "\\" in ref or not path.resolve().is_relative_to(root):
            raise ConfigurationError("Prediction path must be relative POSIX and remain inside the artifact directory")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != artifact["content_sha256"]:
            raise ConfigurationError("Prediction artifact content digest mismatch")
        rows = [json.loads(line) for line in payload.decode().splitlines()]
        classes = tuple(artifact["class_names"])
        validated = prediction_records([row["sample_id"] for row in rows], [row["y_true"] for row in rows],
                                       [row["y_pred"] for row in rows], classes)
        if (artifact["schema_version"] != 1 or len(rows) != artifact["count"]
                or _population(validated, classes) != artifact["population_sha256"]
                or content_hash([row["sample_id"] for row in validated]) != artifact["order_sha256"]):
            raise ConfigurationError("Prediction artifact metadata mismatch")
        return validated, classes
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ConfigurationError(f"Invalid prediction artifact: {exc}") from exc


def pair_predictions(left: dict[str, Any], right: dict[str, Any], left_directory: str | Path,
                     right_directory: str | Path) -> dict[str, Any]:
    a, names_a = read_predictions(left, left_directory)
    b, names_b = read_predictions(right, right_directory)
    by_a = {row["sample_id"]: row for row in a}
    by_b = {row["sample_id"]: row for row in b}
    if names_a != names_b or set(by_a) != set(by_b):
        raise ConfigurationError("Paired outcomes have different classes or sample populations")
    ids = sorted(by_a)
    if any(by_a[item]["y_true"] != by_b[item]["y_true"] for item in ids):
        raise ConfigurationError("Paired outcomes disagree on ground-truth labels")
    return {"sample_ids": ids, "class_names": list(names_a),
            "y_true": np.asarray([by_a[item]["y_true"] for item in ids]),
            "left_predictions": np.asarray([by_a[item]["y_pred"] for item in ids]),
            "right_predictions": np.asarray([by_b[item]["y_pred"] for item in ids])}
