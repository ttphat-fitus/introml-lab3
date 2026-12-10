"""Create and read a small Oxford-IIIT Pet image gallery for the demo."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from torchvision.datasets import OxfordIIITPet

from .config import ConfigurationError, configured_path, load_yaml, repository_root
from .datasets import normalize_label
from .model import ClipModel


DEFAULT_INDEX = Path("data/gallery/oxford-pets")


def build_pet_gallery(
    *,
    count_per_class: int = 3,
    seed: int = 42,
    index_dir: str | Path = DEFAULT_INDEX,
) -> Path:
    """Index a deterministic sample from the official trainval split only."""
    if count_per_class < 1:
        raise ConfigurationError("count_per_class must be at least 1")
    config = load_yaml("configs/eval/oxford_iiit_pet.yaml")
    data_root = configured_path(config["data_dir"])
    try:
        dataset = OxfordIIITPet(root=str(data_root), split="trainval", target_types="category", download=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the Oxford-IIIT Pet trainval split from {data_root}: {exc}"
        ) from exc

    class_names = list(config["class_names"])
    dataset_classes = [str(name) for name in dataset.classes]
    configured_order = {normalize_label(name): index for index, name in enumerate(class_names)}
    if {normalize_label(name) for name in dataset_classes} != set(configured_order):
        raise ConfigurationError("Oxford-IIIT Pet classes differ from the pinned project configuration")
    source_target_map = [configured_order[normalize_label(name)] for name in dataset_classes]
    source_labels = np.asarray(dataset._labels, dtype=np.int64)
    labels = np.asarray([source_target_map[int(label)] for label in source_labels], dtype=np.int64)
    rng = random.Random(seed)
    selected: list[int] = []
    for class_index in range(len(class_names)):
        candidates = np.flatnonzero(labels == class_index).tolist()
        selected.extend(sorted(rng.sample(candidates, min(count_per_class, len(candidates)))))
    selected.sort()

    images = [dataset[index][0].convert("RGB") for index in selected]
    model_config = config["model"]
    model = ClipModel(model_config["id"], revision=model_config["revision"])
    embeddings = model.encode_images(images)

    output_dir = Path(index_dir)
    if not output_dir.is_absolute():
        output_dir = repository_root() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = output_dir / "image-embeddings.npy"
    np.save(embedding_path, embeddings)
    entries = []
    for row, index in enumerate(selected):
        image_path = Path(dataset._images[index])
        entries.append(
            {
                "id": image_path.stem,
                "label": class_names[int(labels[index])],
                "image_path": image_path.relative_to(data_root).as_posix(),
                "source_split": "trainval",
                "source_index": int(index),
                "embedding_row": row,
            }
        )
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "oxford_iiit_pet",
        "dataset_source": config["source"],
        "dataset_license": config["usage_terms"],
        "split": "trainval",
        "selection_seed": seed,
        "count_per_class": count_per_class,
        "model": model.metadata(),
        "embedding_file": embedding_path.name,
        "entries": entries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


class GalleryIndex:
    """Load the gallery index, checking that the model revision matches and all images are present."""

    def __init__(self, manifest_path: str | Path, expected_model_revision: str) -> None:
        path = Path(manifest_path)
        if not path.is_absolute():
            path = repository_root() / path
        if not path.is_file():
            raise FileNotFoundError(
                f"Gallery index is missing: {path}. Run `clip-gallery --count-per-class 3` to build it."
            )
        self.manifest_path = path
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        actual_revision = self.manifest.get("model", {}).get("revision")
        if actual_revision != expected_model_revision:
            raise ValueError(
                "Gallery embeddings use model revision "
                f"{actual_revision!r}, expected {expected_model_revision!r}; rebuild the gallery index."
            )
        embedding_path = path.parent / str(self.manifest.get("embedding_file", ""))
        if not embedding_path.is_file():
            raise FileNotFoundError(f"Gallery embeddings are missing: {embedding_path}; rebuild the gallery index.")
        self.embeddings = np.load(embedding_path, allow_pickle=False).astype(np.float32)
        self.entries: list[dict[str, Any]] = self.manifest.get("entries", [])
        if not self.entries or len(self.entries) != len(self.embeddings):
            raise ValueError("Gallery manifest and embedding rows do not match; rebuild the gallery index.")
        self.data_root = configured_path("data/cache/torchvision")
        missing = [entry["id"] for entry in self.entries if not (self.data_root / entry["image_path"]).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Gallery source images are missing for {len(missing)} indexed items; regenerate data or rebuild the index."
            )

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[dict[str, Any], float]]: #embeddings @query ->[111] -> argsort --> top k
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query and gallery embedding dimensions differ; rebuild the gallery index.")
        scores = self.embeddings @ query
        order = np.argsort(scores)[::-1][: min(top_k, len(scores))]
        return [(self.entries[int(index)], float(scores[int(index)])) for index in order]

    def image_path(self, entry: dict[str, Any]) -> Path:
        return self.data_root / str(entry["image_path"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clip-gallery", description="Build the local CLIP demo gallery")
    parser.add_argument("--count-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(DEFAULT_INDEX))
    args = parser.parse_args(argv)
    try:
        path = build_pet_gallery(count_per_class=args.count_per_class, seed=args.seed, index_dir=args.output)
    except (ConfigurationError, RuntimeError, ValueError, OSError) as exc:
        print(f"clip-gallery: error: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
