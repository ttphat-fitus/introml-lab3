"""Portable, content-identified inputs for the R13/R18 handoff."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ConfigurationError

FEATURE_SPACE = "projected_l2_512"


def _immutable_array(value: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(value)
    _require(not array.dtype.hasobject, "Object arrays are not allowed in feature inputs")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def content_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(content_hash({"dtype": array.dtype.str, "shape": list(array.shape)}).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigurationError(message)


def _normalized(values: np.ndarray, rows: int, description: str) -> None:
    _require(values.shape == (rows, 512), f"{description} must have shape ({rows}, 512)")
    _require(values.dtype.kind == "f" and np.isfinite(values).all(), f"{description} must be finite floats")
    _require(np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4, rtol=0),
             f"{description} must contain unit L2 rows (tolerance 1e-4)")


@dataclass(frozen=True)
class FeaturePartition:
    features: np.ndarray
    targets: np.ndarray
    sample_ids: tuple[str, ...]
    split: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", _immutable_array(self.features))
        object.__setattr__(self, "targets", _immutable_array(self.targets))
        object.__setattr__(self, "sample_ids", tuple(self.sample_ids))

    @cached_property
    def _normalized_features(self) -> bool:
        _normalized(self.features, len(self.sample_ids), "Image features")
        return True

    def validate(self, class_count: int, expected_split: str | None = None) -> None:
        _require(self.split in {"train_pool", "validation", "test"}, "Unknown feature split")
        if expected_split:
            _require(self.split == expected_split, f"Expected {expected_split}, got {self.split}")
        _require(len(self.sample_ids) > 0, "Feature partition is empty")
        _require(all(isinstance(x, str) and x.strip() for x in self.sample_ids), "Sample IDs must be nonempty strings")
        _require(len(set(self.sample_ids)) == len(self.sample_ids), "Duplicate sample IDs")
        self._normalized_features
        _require(self.targets.shape == (len(self.sample_ids),) and self.targets.dtype.kind in "iu",
                 "Targets must be a one-dimensional integer array aligned to sample IDs")
        _require(set(self.targets.tolist()) == set(range(class_count)),
                 "Partition must support every class and contain no out-of-range labels")

    @cached_property
    def identity(self) -> str:
        order = np.asarray(sorted(range(len(self.sample_ids)), key=self.sample_ids.__getitem__), dtype=np.int64)
        return content_hash({"split": self.split, "ids": [self.sample_ids[i] for i in order],
                             "features": array_hash(self.features[order]),
                             "targets": array_hash(self.targets[order])})


@dataclass(frozen=True)
class TextClassifier:
    weights: np.ndarray
    class_names: tuple[str, ...]
    model: dict[str, str]
    prompt: dict[str, Any]
    feature_space: str = FEATURE_SPACE

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", _immutable_array(self.weights))
        object.__setattr__(self, "class_names", tuple(self.class_names))

    @cached_property
    def _weights_identity(self) -> str:
        return array_hash(self.weights)

    def validate(self) -> None:
        _require(self.feature_space == FEATURE_SPACE, "Text classifier feature-space mismatch")
        _require(len(self.class_names) >= 2 and len(set(self.class_names)) == len(self.class_names),
                 "Text classes must be unique and contain at least two labels")
        _require(all(isinstance(x, str) and x.strip() for x in self.class_names), "Invalid class names")
        _normalized(self.weights, len(self.class_names), "Text classifier")
        _require(bool(self.model.get("id")) and bool(re.fullmatch(r"[0-9a-f]{40}", self.model.get("revision", ""))),
                 "Text model must pin an ID and immutable 40-character revision")
        rendered = self.prompt.get("rendered_prompts")
        _require(bool(self.prompt.get("strategy_id")) and isinstance(rendered, list)
                 and len(rendered) == len(self.class_names), "Prompt must identify a strategy and rendered strings per class")
        _require(all(isinstance(row, list) and row and all(isinstance(x, str) and x.strip() for x in row)
                     for row in rendered), "Rendered prompts must be nonempty string lists")

    @property
    def identity(self) -> str:
        return content_hash({"weights": self._weights_identity, "classes": self.class_names,
                             "model": self.model, "prompt": self.prompt, "feature_space": self.feature_space})


@dataclass(frozen=True)
class FeatureBundle:
    train_pool: FeaturePartition
    validation: FeaturePartition
    text: TextClassifier
    metadata: dict[str, Any]

    def validate(self) -> None:
        self.text.validate()
        count = len(self.text.class_names)
        self.train_pool.validate(count, "train_pool")
        self.validation.validate(count, "validation")
        _require(not (set(self.train_pool.sample_ids) & set(self.validation.sample_ids)),
                 "Training and validation sample identities overlap")
        required = ("dataset", "version", "class_names", "model", "preprocessing_sha256", "feature_space",
                    "split_seed", "validation_fraction", "source_splits", "data_kind")
        _require(all(key in self.metadata for key in required), f"Feature metadata requires {required}")
        _require(bool(self.metadata["dataset"]) and bool(self.metadata["version"]), "Dataset/version missing")
        _require(self.metadata["feature_space"] == FEATURE_SPACE, "Image feature-space mismatch")
        _require(tuple(self.metadata["class_names"]) == self.text.class_names, "Class-order mismatch")
        _require(self.metadata["model"] == self.text.model, "Image/text model revision mismatch")
        _require(bool(re.fullmatch(r"[0-9a-f]{64}", self.metadata["preprocessing_sha256"])),
                 "Preprocessing identity must be a SHA-256 digest")
        _require(type(self.metadata["split_seed"]) is int and 0 < self.metadata["validation_fraction"] < 1,
                 "Invalid validation split metadata")
        _require(self.metadata["data_kind"] in {"benchmark", "synthetic"}, "Declare benchmark or synthetic data_kind")
        sources = self.metadata["source_splits"]
        _require(isinstance(sources, dict) and bool(sources.get("train_pool"))
                 and sources.get("train_pool") == sources.get("validation")
                 and sources["train_pool"] != sources.get("test"), "Invalid source split provenance")

    @property
    def identity(self) -> str:
        return content_hash({"metadata": self.metadata, "train_pool": self.train_pool.identity,
                             "validation": self.validation.identity, "text": self.text.identity})

    def identities(self) -> dict[str, Any]:
        self.validate()
        return {"bundle": self.identity, "metadata": self.metadata,
                "train_pool": self.train_pool.identity, "validation": self.validation.identity,
                "text": self.text.identity}


def _safe_relative(root: Path, value: str) -> Path:
    path = Path(value)
    _require(not path.is_absolute() and "\\" not in value, "Cache references must be portable relative POSIX paths")
    result = (root / path).resolve()
    _require(result.is_relative_to(root.resolve()), "Cache reference escapes manifest directory")
    return result


def save_feature_bundle(bundle: FeatureBundle, directory: str | Path) -> Path:
    """Write selection inputs only; an R13 cache may store test separately."""
    bundle.validate()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    partitions = {}
    for name in ("train_pool", "validation"):
        part = getattr(bundle, name)
        np.savez(root / f"{name}.npz", features=part.features, targets=part.targets,
                 sample_ids=np.asarray(part.sample_ids, dtype=str))
        partitions[name] = {"path": f"{name}.npz", "identity": part.identity}
    np.savez(root / "text.npz", weights=bundle.text.weights)
    manifest = {"schema_version": 1, "metadata": bundle.metadata, "partitions": partitions,
                "text": {"path": "text.npz", "class_names": bundle.text.class_names,
                         "model": bundle.text.model, "prompt": bundle.text.prompt,
                         "feature_space": bundle.text.feature_space, "identity": bundle.text.identity},
                "identity": bundle.identity}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def load_feature_bundle(manifest_path: str | Path) -> FeatureBundle:
    """Load just train_pool, validation and text; never load an optional test file."""
    path = Path(manifest_path)
    try:
        manifest = json.loads(path.read_text())
        _require(manifest["schema_version"] == 1, "Unsupported feature schema")
        parts = {}
        for name in ("train_pool", "validation"):
            entry = manifest["partitions"][name]
            with np.load(_safe_relative(path.parent, entry["path"]), allow_pickle=False) as arrays:
                parts[name] = FeaturePartition(arrays["features"], arrays["targets"],
                                               tuple(arrays["sample_ids"].tolist()), name)
            _require(parts[name].identity == entry["identity"], f"Corrupt {name} feature identity")
        entry = manifest["text"]
        with np.load(_safe_relative(path.parent, entry["path"]), allow_pickle=False) as arrays:
            text = TextClassifier(arrays["weights"], tuple(entry["class_names"]), entry["model"],
                                  entry["prompt"], entry["feature_space"])
        _require(text.identity == entry["identity"], "Corrupt text classifier identity")
        bundle = FeatureBundle(parts["train_pool"], parts["validation"], text, manifest["metadata"])
        bundle.validate()
        _require(bundle.identity == manifest["identity"], "Corrupt feature bundle identity")
        return bundle
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise ConfigurationError(f"Invalid feature bundle {path}: {exc}") from exc
