"""Prepare the R14–R17 selection bundle from R13's image-feature cache."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ..config import ConfigurationError, load_yaml
from ..features import get_features
from ..model import ClipModel
from .contracts import FEATURE_SPACE, FeatureBundle, FeaturePartition, save_feature_bundle
from .prompts import starting_text_classifier
from .selection import load_protocol, validate_protocol


def prepare_feature_bundle(config: dict[str, Any], protocol: dict[str, Any], *,
                           cache_root: str | Path | None = None, model: Any = None,
                           batch_size: int = 64) -> FeatureBundle:
    """Read/encode official train minus validation and validation; never open test."""
    if (config["model"] != protocol["model"] or config.get("seed", 42) != protocol["split_seed"]
            or config.get("validation_fraction", 0.1) != protocol["validation_fraction"]):
        raise ConfigurationError("Dataset configuration differs from the few-shot protocol")
    if not protocol["starting_prompts"].get(config["dataset"], {}).get("strategy_id"):
        raise ConfigurationError(f"{config['dataset']} requires a versioned starting prompt from R12")
    if model is None:
        model = ClipModel(config["model"]["id"], revision=config["model"]["revision"])
    text = starting_text_classifier(config, model, protocol)
    cached = {split: get_features(config, split, model=model, batch_size=batch_size, cache_root=cache_root)
              for split in ("train_pool", "validation")}
    train, validation = cached["train_pool"], cached["validation"]
    if train.metadata["preprocessing_sha256"] != validation.metadata["preprocessing_sha256"]:
        raise ConfigurationError("Train and validation caches use different image preprocessing")
    train_source = train.metadata["context"]["source_split"]
    if validation.metadata["context"]["source_split"] != train_source or train_source == "test":
        raise ConfigurationError("Selection caches must share the official training source")
    parts = {split: FeaturePartition(value.features, value.targets, tuple(value.item_ids), split)
             for split, value in cached.items()}
    metadata = {"dataset": config["dataset"], "version": config["version"],
                "class_names": list(config["class_names"]), "model": dict(config["model"]),
                "preprocessing_sha256": train.metadata["preprocessing_sha256"],
                "preprocessing": train.metadata["preprocessing"], "feature_space": FEATURE_SPACE,
                "split_seed": int(config.get("seed", 42)),
                "validation_fraction": float(config.get("validation_fraction", 0.1)),
                "source_splits": {"train_pool": train_source, "validation": train_source, "test": "test"},
                "data_kind": "benchmark"}
    bundle = FeatureBundle(parts["train_pool"], parts["validation"], text, metadata)
    validate_protocol(protocol, bundle)
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Dataset YAML under configs/eval")
    parser.add_argument("--protocol", default="configs/fewshot/protocol-v1.yaml")
    parser.add_argument("--cache-root", help="R13 .npy cache root")
    parser.add_argument("--output", required=True, help="Empty output directory for the selection bundle")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output must be an empty directory")
    try:
        bundle = prepare_feature_bundle(load_yaml(args.config), load_protocol(args.protocol),
                                        cache_root=args.cache_root, batch_size=args.batch_size)
        print(save_feature_bundle(bundle, output))
    except (ConfigurationError, RuntimeError, OSError, ValueError) as exc:
        parser.exit(2, f"fewshot-cache: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
