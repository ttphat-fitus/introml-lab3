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

Run from the command line:
    python -m clip_lab.features --config configs/eval/cifar10.yaml
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigurationError, load_yaml, repository_root
from .datasets import SPLITS, load_benchmark
from .evaluate import _encode_images
from .model import ClipModel

DEFAULT_CACHE_ROOT = "data/cache/features"


@dataclass(frozen=True)
class FeatureSet:
    features: np.ndarray   # [N, 512] float32
    targets: np.ndarray    # [N] int64
    item_ids: list[str]    # [N]
    from_cache: bool       # True if read back, False if just encoded


def cache_dir(config: dict[str, Any], cache_root: str | Path | None = None) -> Path:
    """data/cache/features/<dataset>/<revision>: a new model revision never reuses old features."""
    root = Path(cache_root) if cache_root else repository_root() / DEFAULT_CACHE_ROOT
    return root / str(config["dataset"]) / str(config["model"]["revision"])


def _paths(directory: Path, split: str) -> dict[str, Path]:
    return {name: directory / f"{split}_{name}.npy" for name in ("features", "item_ids", "targets")}


def is_cached(config: dict[str, Any], split: str, cache_root: str | Path | None = None) -> bool:
    return all(path.exists() for path in _paths(cache_dir(config, cache_root), split).values())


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

    if all(path.exists() for path in paths.values()):
        features = np.load(paths["features"], allow_pickle=False)
        item_ids = np.load(paths["item_ids"], allow_pickle=False).tolist()
        targets = np.load(paths["targets"], allow_pickle=False)
        if item_ids != bundle.item_ids:
            raise ConfigurationError(
                f"Cached item_ids in {paths['item_ids']} do not match the current {split} split order "
                "(dataset or split settings changed?). Delete that cache folder and run again."
            )
        if not np.array_equal(targets, bundle.targets):
            raise ConfigurationError(f"Cached targets in {paths['targets']} do not match the dataset labels")
        _check_features(features, len(item_ids), str(paths["features"]))
        return FeatureSet(features, targets, item_ids, from_cache=True)
    if any(path.exists() for path in paths.values()):
        raise ConfigurationError(f"Incomplete cache for {split} in {directory}; delete those files and run again")

    if model is None:
        model = ClipModel(config["model"]["id"], revision=config["model"]["revision"])
    if model.revision != config["model"]["revision"]:
        raise ConfigurationError("Model revision differs from the dataset config; the cache folder would be mislabeled")
    # _encode_images checks that the loader returned images in bundle.item_ids order,
    # so row i of the features is always item_ids[i] / targets[i].
    features = _encode_images(bundle, model, batch_size).astype(np.float32)
    _check_features(features, len(bundle.item_ids), f"{split} encoding")
    targets = np.asarray(bundle.targets, dtype=np.int64)

    directory.mkdir(parents=True, exist_ok=True)
    np.save(paths["item_ids"], np.asarray(bundle.item_ids, dtype=str), allow_pickle=False)
    np.save(paths["targets"], targets, allow_pickle=False)
    np.save(paths["features"], features, allow_pickle=False)  # written last: present => the others are too
    return FeatureSet(features, targets, list(bundle.item_ids), from_cache=False)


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
            if model is None and not is_cached(config, split, args.cache_root):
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
