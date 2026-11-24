"""Baseline, validation prompt selection, and final test evaluation."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import __version__
from .config import ConfigurationError, load_yaml, repository_root
from .datasets import BenchmarkBundle, load_benchmark
from .metrics import classification_metrics
from .model import ClipModel
from .prompts import PromptSet, build_class_embeddings, load_baseline, load_candidates
from .predictions import write_predictions


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment(model: ClipModel) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "clip_lab": __version__,
        "torch": torch.__version__,
        "torchvision": _installed_version("torchvision"),
        "sentence_transformers": _installed_version("sentence-transformers"),
        "scikit_learn": _installed_version("scikit-learn"),
        "numpy": _installed_version("numpy"),
        "device": model.device,
    }


def _encode_images(bundle: BenchmarkBundle, model: ClipModel, batch_size: int) -> np.ndarray:
    all_embeddings: list[np.ndarray] = []
    seen_ids: list[str] = []
    for images, _targets, item_ids in bundle.loader:
        all_embeddings.append(model.encode_images(images, batch_size=batch_size))
        seen_ids.extend(item_ids)
    if not all_embeddings:
        raise RuntimeError(f"The {bundle.name} evaluation split contains no images")
    if seen_ids != bundle.item_ids:
        raise RuntimeError("Evaluation loader order differed from the recorded benchmark order")
    embeddings = np.concatenate(all_embeddings, axis=0)
    if len(embeddings) != len(bundle.targets):
        raise RuntimeError("Image embedding count does not match benchmark label count")
    return embeddings


def _metric_result(
    image_embeddings: np.ndarray,
    bundle: BenchmarkBundle,
    model: ClipModel,
    prompt_set: PromptSet,
    class_metadata: dict[str, Any],
) -> dict[str, Any]:
    text_embeddings = build_class_embeddings(
        model,
        bundle.class_names,
        prompt_set,
        class_metadata=class_metadata,
    )
    scores = image_embeddings @ text_embeddings.T
    metrics = classification_metrics(bundle.targets, scores, bundle.class_names)
    return metrics


def _persist_predictions(run: dict[str, Any], bundle: BenchmarkBundle, output_path: Path,
                         suffix: str) -> None:
    """Keep aggregate metrics compact while retaining auditable paired evidence."""
    metrics = run["metrics"]
    predictions = metrics.pop("predictions")
    path = output_path.with_name(f"{output_path.stem}_{suffix}.predictions.jsonl")
    run["prediction_artifact"] = write_predictions(
        path, bundle.item_ids, bundle.targets, predictions, bundle.class_names, expected_metrics=metrics)


def _make_result(
    *,
    config: dict[str, Any],
    bundle: BenchmarkBundle,
    model: ClipModel,
    prompt_set: PromptSet,
    metrics: dict[str, Any],
    elapsed_seconds: float,
    split: str,
) -> dict[str, Any]:
    model_cfg = config["model"]
    prompt_payload = {
        "id": prompt_set.strategy_id,
        "templates": list(prompt_set.templates),
        "source": prompt_set.source,
        "aggregation": prompt_set.aggregation,
    }
    prompt_hash = hashlib.sha256(
        json.dumps(prompt_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 2,
        "run_id": f"{_slug(bundle.name)}_{_slug(split)}_{_slug(prompt_set.strategy_id)}_{_timestamp()}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": bundle.name,
            "version": bundle.version,
            "source": bundle.source,
            "usage_terms": bundle.usage_terms,
            "split": split,
            "source_split": config["train_split"] if split == "validation" else config["test_split"],
            "count": int(len(bundle.targets)),
            "class_names": bundle.class_names,
            "split_seed": int(config.get("seed", 42)),
            "split_indices": bundle.split_indices,
            "split_indices_sha256": bundle.split_digest,
        },
        "model": model.metadata(),
        "configured_model": {"id": model_cfg["id"], "revision": model_cfg["revision"]},
        "prompt": {**prompt_payload, "sha256": prompt_hash},
        "metrics": metrics,
        "runtime_seconds": round(float(elapsed_seconds), 3),
        "environment": _environment(model),
    }


def _write_result(result: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    per_class_path = output_path.with_name(output_path.stem + "_per_class.csv")
    with per_class_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for class_name, values in result["metrics"]["per_class"].items():
            writer.writerow(
                [
                    class_name,
                    values["precision"],
                    values["recall"],
                    values["f1"],
                    values["support"],
                ]
            )
    return output_path


def _output_dir(dataset: str) -> Path:
    return repository_root() / "outputs" / "metrics" / dataset


def _load_run_context(config_path: str | Path, split: str, batch_size: int) -> tuple[dict[str, Any], BenchmarkBundle, ClipModel, np.ndarray]:
    config = load_yaml(config_path)
    model_config = config.get("model", {})
    if not model_config.get("id") or not model_config.get("revision"):
        raise ConfigurationError("Evaluation config must pin both model.id and model.revision")
    bundle = load_benchmark(config, split, batch_size=batch_size)
    model = ClipModel(model_config["id"], revision=model_config["revision"])
    image_embeddings = _encode_images(bundle, model, batch_size)
    return config, bundle, model, image_embeddings


def run_baseline(config_path: str | Path, split: str, batch_size: int = 64) -> Path:
    started = time.perf_counter()
    config, bundle, model, image_embeddings = _load_run_context(config_path, split, batch_size)
    prompt_set = load_baseline(config, bundle.class_names)
    metrics = _metric_result(image_embeddings, bundle, model, prompt_set, {})
    result = _make_result(
        config=config,
        bundle=bundle,
        model=model,
        prompt_set=prompt_set,
        metrics=metrics,
        elapsed_seconds=time.perf_counter() - started,
        split=split,
    )
    path = _output_dir(bundle.name) / f"baseline_{split}_{_timestamp()}.json"
    _persist_predictions(result, bundle, path, "baseline")
    return _write_result(result, path)


def select_prompt_strategy(config_path: str | Path, batch_size: int = 64) -> Path:
    """Evaluate the baseline and all preregistered candidates on validation only."""
    started = time.perf_counter()
    config, bundle, model, image_embeddings = _load_run_context(config_path, "validation", batch_size)
    baseline = load_baseline(config, bundle.class_names)
    candidates, class_metadata = load_candidates(config, bundle.class_names)
    baseline_metrics = _metric_result(image_embeddings, bundle, model, baseline, {})
    candidate_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_rows.append(
            {
                "id": candidate.strategy_id,
                "templates": list(candidate.templates),
                "aggregation": candidate.aggregation,
                "source": candidate.source,
                "metrics": _metric_result(image_embeddings, bundle, model, candidate, class_metadata),
            }
        )
    if not candidate_rows:
        raise ConfigurationError("No prompt candidates available for validation selection")
    winner = max(
        candidate_rows,
        key=lambda row: (
            row["metrics"]["top1_accuracy"],
            row["metrics"]["macro_f1"],
            -len(row["templates"]),
            row["id"],
        ),
    )
    result = {
        "schema_version": 2,
        "selection_id": f"{bundle.name}_validation_selection_{_timestamp()}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": bundle.name,
        "validation_split": "validation",
        "selection_metric": "top1_accuracy",
        "tie_breaker": "macro_f1, then fewer prompts, then strategy id",
        "model": model.metadata(),
        "baseline": {
            "id": baseline.strategy_id,
            "templates": list(baseline.templates),
            "metrics": baseline_metrics,
        },
        "candidate_results": candidate_rows,
        "selected_strategy": winner,
        "dataset_provenance": {
            "source": bundle.source,
            "version": bundle.version,
            "source_split": config["train_split"],
            "validation_count": len(bundle.targets),
            "split_seed": int(config.get("seed", 42)),
            "split_indices": bundle.split_indices,
            "split_indices_sha256": bundle.split_digest,
        },
        "experiment_config": "configs/experiments/prompt-strategies.yaml",
        "runtime_seconds": round(float(time.perf_counter() - started), 3),
        "environment": _environment(model),
        "warning": "Validation selection only; do not use this file as evidence of final test performance.",
    }
    path = _output_dir(bundle.name) / f"selection_validation_{_timestamp()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _persist_predictions(result["baseline"], bundle, path, "baseline")
    for index, candidate in enumerate(candidate_rows):
        # selected_strategy points to the winning candidate and shares this descriptor.
        _persist_predictions(candidate, bundle, path, f"candidate_{index}")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_final_comparison(
    config_path: str | Path,
    selection_path: str | Path,
    batch_size: int = 64,
) -> Path:
    started = time.perf_counter()
    selection_file = Path(selection_path)
    if not selection_file.is_absolute():
        selection_file = repository_root() / selection_file
    if not selection_file.is_file():
        raise ConfigurationError(f"Validation selection file not found: {selection_file}")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    if selection.get("validation_split") != "validation":
        raise ConfigurationError("Final evaluation requires a selection file created from validation")

    config = load_yaml(config_path)
    model_config = config.get("model", {})
    selected = selection.get("selected_strategy", {})
    if selection.get("dataset") != config.get("dataset"):
        raise ConfigurationError("Selection file dataset does not match evaluation config")
    if selection.get("model", {}).get("revision") != model_config.get("revision"):
        raise ConfigurationError("Selection file model revision does not match evaluation config")
    candidates, class_metadata = load_candidates(config, config["class_names"])
    matching = [candidate for candidate in candidates if candidate.strategy_id == selected.get("id")]
    if len(matching) != 1 or list(matching[0].templates) != selected.get("templates"):
        raise ConfigurationError("Selected prompt strategy no longer matches the versioned experiment config")

    bundle = load_benchmark(config, "test", batch_size=batch_size)
    model = ClipModel(model_config["id"], revision=model_config["revision"])
    image_embeddings = _encode_images(bundle, model, batch_size)
    baseline = load_baseline(config, bundle.class_names)
    baseline_metrics = _metric_result(image_embeddings, bundle, model, baseline, {})
    selected_metrics = _metric_result(image_embeddings, bundle, model, matching[0], class_metadata)

    baseline_result = _make_result(
        config=config,
        bundle=bundle,
        model=model,
        prompt_set=baseline,
        metrics=baseline_metrics,
        elapsed_seconds=time.perf_counter() - started,
        split="test",
    )
    selected_result = _make_result(
        config=config,
        bundle=bundle,
        model=model,
        prompt_set=matching[0],
        metrics=selected_metrics,
        elapsed_seconds=time.perf_counter() - started,
        split="test",
    )
    result = {
        "schema_version": 2,
        "run_id": f"{bundle.name}_final_test_{_timestamp()}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": bundle.name,
        "split": "test",
        "selection_file": selection_file.relative_to(repository_root()).as_posix()
        if selection_file.is_relative_to(repository_root())
        else selection_file.as_posix(),
        "model": model.metadata(),
        "baseline": baseline_result,
        "selected": selected_result,
        "delta_selected_minus_baseline": {
            key: selected_metrics[key] - baseline_metrics[key]
            for key in ("top1_accuracy", "mean_per_class_accuracy", "macro_f1")
        },
        "runtime_seconds": round(float(time.perf_counter() - started), 3),
        "environment": _environment(model),
        "warning": "Paper-reported values are external references; this is the selected B-32 project comparison.",
    }
    path = _output_dir(bundle.name) / f"final_test_{_timestamp()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _persist_predictions(result["baseline"], bundle, path, "baseline")
    _persist_predictions(result["selected"], bundle, path, "selected")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
