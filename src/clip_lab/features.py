"""R13: image-feature cache (.npy). Encode each image once, reuse it in every few-shot run.

Layout (data/cache/ is in .gitignore):

    data/cache/features/<dataset>/<model revision>/
        <split>_features.npy   float32 [N, 512], one L2-normalized CLIP image embedding per row
        <split>_item_ids.npy   str [N], row i of the features is this image
        <split>_targets.npy    int64 [N], label of row i (index into config class_names)

<split> is train_pool, validation or test (see datasets.load_benchmark).

get_features() first loads the split's item_ids from the dataset (cheap: no model).
If the cache exists it is read back and its item_ids must match that order exactly;
otherwise the images are encoded once and written.
Each split also has a manifest recording encoder, processor, dataset and array
identities. Legacy three-file caches need regeneration in a new cache root;
their original preprocessing cannot be inferred from normalized vectors.

Run from the command line:
    python -m clip_lab.features --config configs/eval/cifar10.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigurationError, load_yaml, repository_root
from .datasets import SPLITS, load_benchmark
from .evaluate import _encode_images
from .model import ClipModel
from .fewshot.contracts import FEATURE_SPACE, array_hash, content_hash

DEFAULT_CACHE_ROOT = "data/cache/features"


@dataclass(frozen=True)
class FeatureSet:
    features: np.ndarray   # [N, 512] float32
    targets: np.ndarray    # [N] int64
    item_ids: list[str]    # [N]
    from_cache: bool       # True if read back, False if just encoded
    metadata: dict[str, Any]


def cache_dir(config: dict[str, Any], cache_root: str | Path | None = None) -> Path:
    """data/cache/features/<dataset>/<revision>: a new model revision never reuses old features."""
    root = Path(cache_root) if cache_root else repository_root() / DEFAULT_CACHE_ROOT
    return root / str(config["dataset"]) / str(config["model"]["revision"])


def _paths(directory: Path, split: str) -> dict[str, Path]:
    if split not in SPLITS:
        raise ConfigurationError(f"split must be one of {SPLITS}")
    return {name: directory / f"{split}_{name}.npy" for name in ("features", "item_ids", "targets")}


def is_cached(config: dict[str, Any], split: str, cache_root: str | Path | None = None) -> bool:
    directory = cache_dir(config, cache_root)
    return (all(path.exists() for path in _paths(directory, split).values())
            and (directory / f"{split}_manifest.json").is_file())


def _context(config: dict[str, Any], split: str) -> dict[str, Any]:
    return {"dataset": config["dataset"], "version": config["version"],
            "source": config["source"], "class_names": config["class_names"],
            "loader": config.get("loader", "torchvision"), "model": config["model"],
            "feature_space": FEATURE_SPACE, "split": split,
            "split_seed": int(config.get("seed", 42)),
            "validation_fraction": float(config.get("validation_fraction", 0.1)),
            "source_split": "test" if split == "test" else
                "trainval" if config["dataset"] == "oxford_iiit_pet" else "train"}


def _check_model(model: Any, config: dict[str, Any]) -> dict[str, Any]:
    if {"id": model.model_id, "revision": model.revision} != config["model"]:
        raise ConfigurationError("Model ID/revision differs from the dataset config; cache would be mislabeled")
    preprocessing = model.preprocessing_metadata()
    # Canonicalize tuples/enums to the same JSON representation after roundtrip.
    return json.loads(json.dumps(preprocessing, sort_keys=True, allow_nan=False))


def _check_features(features: np.ndarray, count: int, where: str) -> None:
    if features.shape != (count, 512) or features.dtype != np.float32:
        raise ConfigurationError(f"{where}: expected float32 features of shape ({count}, 512), got {features.dtype} {features.shape}")
    if not np.isfinite(features).all():
        raise ConfigurationError(f"{where}: features contain NaN or inf")
    if not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-4, rtol=0):
        raise ConfigurationError(f"{where}: feature rows are not L2-normalized")


def get_features(
    config: dict[str, Any],
    split: str,
    *,
    model: Any = None,
    batch_size: int = 64,
    cache_root: str | Path | None = None,
) -> FeatureSet:
    """Return the image features of one split, reading the cache if it exists, else encoding and saving."""
    bundle = load_benchmark(config, split, batch_size=batch_size)  # gives item_ids/targets in canonical order
    directory = cache_dir(config, cache_root)
    paths = _paths(directory, split)
    manifest_path = directory / f"{split}_manifest.json"
    expected = _context(config, split)

    if all(path.exists() for path in paths.values()):
        if not manifest_path.exists():
            raise ConfigurationError(
                f"Legacy cache in {directory} has no provenance manifest. Regenerate in a new --cache-root; "
                "do not attach guessed processor metadata to existing vectors.")
        try:
            manifest = json.loads(manifest_path.read_text())
            metadata = manifest["metadata"]
            if (manifest["schema_version"] != 1 or manifest["sha256"] != content_hash(
                    {key: value for key, value in manifest.items() if key != "sha256"})):
                raise ConfigurationError("Corrupt feature cache manifest")
            preprocessing = metadata["preprocessing"]
            if metadata["preprocessing_sha256"] != content_hash(preprocessing):
                raise ConfigurationError("Corrupt preprocessing identity")
            arrays = {name: np.load(path, allow_pickle=False) for name, path in paths.items()}
            for name, array in arrays.items():
                if array_hash(array) != manifest["arrays"][name]:
                    raise ConfigurationError(f"Cached {name} content hash mismatch in {paths[name]}")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ConfigurationError(f"Invalid feature cache {manifest_path}: {exc}") from exc
        features, targets = arrays["features"], arrays["targets"]
        item_ids = arrays["item_ids"].tolist()
        if item_ids != bundle.item_ids:
            raise ConfigurationError(
                f"Cached item_ids in {paths['item_ids']} do not match the current {split} split order "
                "(dataset or split settings changed?). Delete that cache folder and run again."
            )
        if not np.array_equal(targets, bundle.targets):
            raise ConfigurationError(f"Cached targets in {paths['targets']} do not match the dataset labels")
        if metadata["context"] != expected:
            raise ConfigurationError("Cached dataset/model/class/split identity differs from current configuration")
        if model is not None and _check_model(model, config) != preprocessing:
            raise ConfigurationError("Cached preprocessing differs from the supplied encoder")
        _check_features(features, len(item_ids), str(paths["features"]))
        if targets.dtype != np.int64:
            raise ConfigurationError("Cached targets must be int64")
        return FeatureSet(features, targets, item_ids, from_cache=True, metadata=metadata)
    if manifest_path.exists() or any(path.exists() for path in paths.values()):
        raise ConfigurationError(f"Incomplete cache for {split} in {directory}; regenerate in a new --cache-root")

    if model is None:
        model = ClipModel(config["model"]["id"], revision=config["model"]["revision"])
    preprocessing = _check_model(model, config)
    # _encode_images checks that the loader returned images in bundle.item_ids order,
    # so row i of the features is always item_ids[i] / targets[i].
    features = _encode_images(bundle, model, batch_size).astype(np.float32)
    _check_features(features, len(bundle.item_ids), f"{split} encoding")
    targets = np.asarray(bundle.targets, dtype=np.int64)
    metadata = {"context": expected, "preprocessing": preprocessing,
                "preprocessing_sha256": content_hash(preprocessing)}
    arrays = {"features": features, "targets": targets, "item_ids": np.asarray(bundle.item_ids, dtype=str)}
    manifest = {"schema_version": 1, "metadata": metadata,
                "arrays": {name: array_hash(array) for name, array in arrays.items()}}
    manifest["sha256"] = content_hash(manifest)

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=f".{split}-") as temporary:
        staging = Path(temporary)
        for name, array in arrays.items():
            path = staging / paths[name].name
            np.save(path, array, allow_pickle=False)
            path.replace(paths[name])
        staged_manifest = staging / manifest_path.name
        staged_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staged_manifest.replace(manifest_path)  # publication marker, written last
    return FeatureSet(features, targets, list(bundle.item_ids), from_cache=False, metadata=metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check the R13 image-feature cache")
    parser.add_argument("--config", required=True, help="Dataset YAML under configs/eval")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cache-root", help=f"Default: {DEFAULT_CACHE_ROOT} inside the repository")
    args = parser.parse_args(argv)
    try:
        config = load_yaml(args.config)
        model = None  # loaded only if some split is not cached yet, then reused for the others
        for split in SPLITS if args.split == "all" else (args.split,):
            directory = cache_dir(config, args.cache_root)
            if (model is None and not any(path.exists() for path in _paths(directory, split).values())
                    and not (directory / f"{split}_manifest.json").exists()):
                model = ClipModel(config["model"]["id"], revision=config["model"]["revision"])
            result = get_features(config, split, model=model, batch_size=args.batch_size, cache_root=args.cache_root)
            source = "read from cache" if result.from_cache else "encoded and saved"
            print(f"{config['dataset']} {split}: {len(result.item_ids)} images, {source}")
        print(cache_dir(config, args.cache_root))
    except (ConfigurationError, RuntimeError, OSError) as exc:
        print(f"features: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
