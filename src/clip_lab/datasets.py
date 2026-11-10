"""Public benchmark loading with stable validation splits and sample IDs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10, OxfordIIITPet

from .config import ConfigurationError, configured_path


def normalize_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


@dataclass
class BenchmarkBundle:
    name: str
    class_names: list[str]
    targets: np.ndarray
    item_ids: list[str]
    split_indices: list[int]
    source: str
    version: str
    usage_terms: str
    loader: DataLoader

    @property
    def split_digest(self) -> str:
        serialized = ",".join(str(index) for index in self.split_indices).encode("ascii")
        return hashlib.sha256(serialized).hexdigest()


class _IndexedImageDataset(Dataset):
    def __init__(
        self,
        dataset: Dataset,
        indices: list[int],
        target_map: list[int],
        item_ids: list[str],
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.target_map = target_map
        self.item_ids = item_ids

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int, str]:
        source_index = self.indices[index]
        image, source_target = self.dataset[source_index]
        target = self.target_map[int(source_target)]
        return image.convert("RGB"), target, self.item_ids[index]


def _collate_images(batch: list[tuple[Any, int, str]]) -> tuple[list[Any], np.ndarray, list[str]]:
    images, targets, item_ids = zip(*batch)
    return list(images), np.asarray(targets, dtype=np.int64), list(item_ids)


def _targets_for(dataset: Any) -> np.ndarray:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        # Torchvision's OxfordIIITPet exposes its category targets as _labels.
        targets = getattr(dataset, "_labels", None)
    if targets is None:
        raise ConfigurationError(
            f"Dataset {type(dataset).__name__} does not expose category labels required for stratification"
        )
    return np.asarray(targets, dtype=np.int64)


def _make_torchvision_dataset(name: str, root: Path, split: str, download: bool) -> Any:
    if name == "cifar10":
        return CIFAR10(root=str(root), train=(split == "train"), download=download)
    if name == "oxford_iiit_pet":
        return OxfordIIITPet(root=str(root), split=split, target_types="category", download=download)
    raise ConfigurationError(f"Unsupported dataset '{name}'. Supported: cifar10, oxford_iiit_pet")


def load_benchmark(
    config: dict[str, Any],
    split: str,
    *,
    batch_size: int = 64,
    download: bool = True,
) -> BenchmarkBundle:
    """Load one official test split or a deterministic validation split.

    Validation is selected from the official training partition with a fixed
    stratified split. No sample is silently substituted if loading fails.
    """
    name = str(config.get("dataset", ""))
    if split not in {"validation", "test"}:
        raise ConfigurationError("split must be 'validation' or 'test'")

    dataset_cfg = config
    cache_root = configured_path(dataset_cfg.get("data_dir", "data/cache/torchvision"))
    if name == "cifar10":
        source_split = "train" if split == "validation" else "test"
    elif name == "oxford_iiit_pet":
        source_split = "trainval" if split == "validation" else "test"
    else:
        raise ConfigurationError(f"Unsupported dataset '{name}'")

    try:
        dataset = _make_torchvision_dataset(name, cache_root, source_split, download)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {name} split '{source_split}' from {cache_root}. "
            "Check the source URL, data access, disk space, and dataset terms. "
            f"Original error: {exc}"
        ) from exc

    class_names = [str(value) for value in dataset_cfg.get("class_names", [])]
    source_classes = [str(value) for value in getattr(dataset, "classes", [])]
    if not class_names or not source_classes:
        raise ConfigurationError(f"No class names found for dataset '{name}'")
    configured_order = {normalize_label(label): idx for idx, label in enumerate(class_names)}
    if len(configured_order) != len(class_names):
        raise ConfigurationError(f"Duplicate normalized class names in {name} configuration")
    missing = [label for label in source_classes if normalize_label(label) not in configured_order]
    extra = [label for label in class_names if normalize_label(label) not in {normalize_label(n) for n in source_classes}]
    if missing or extra:
        raise ConfigurationError(
            f"Class mapping mismatch for {name}; dataset-only labels={missing}, config-only labels={extra}"
        )
    source_target_map = [configured_order[normalize_label(label)] for label in source_classes]

    all_targets = _targets_for(dataset)
    if len(all_targets) != len(dataset):
        raise ConfigurationError(f"Target count does not match examples for {name}/{source_split}")

    if split == "test":
        selected = np.arange(len(dataset), dtype=np.int64)
    else:
        fraction = float(dataset_cfg.get("validation_fraction", 0.1))
        seed = int(dataset_cfg.get("seed", 42))
        if not 0.0 < fraction < 1.0:
            raise ConfigurationError("validation_fraction must be between 0 and 1")
        all_indices = np.arange(len(dataset), dtype=np.int64)
        _, selected = train_test_split(
            all_indices,
            test_size=fraction,
            random_state=seed,
            stratify=all_targets,
        )
        selected = np.sort(selected.astype(np.int64))

    source_selected_targets = all_targets[selected]
    mapped_targets = np.asarray([source_target_map[int(label)] for label in source_selected_targets], dtype=np.int64)
    if name == "oxford_iiit_pet":
        image_paths = getattr(dataset, "_images", None)
        if image_paths is None:
            raise ConfigurationError("Oxford-IIIT Pet loader did not expose stable image filenames")
        item_ids = [Path(image_paths[int(index)]).stem for index in selected]
    else:
        item_ids = [f"cifar10:{source_split}:{int(index):05d}" for index in selected]

    index_list = [int(index) for index in selected]
    indexed_dataset = _IndexedImageDataset(dataset, index_list, source_target_map, item_ids)
    loader = DataLoader(
        indexed_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_images,
    )
    return BenchmarkBundle(
        name=name,
        class_names=class_names,
        targets=mapped_targets,
        item_ids=item_ids,
        split_indices=index_list,
        source=str(dataset_cfg["source"]),
        version=str(dataset_cfg["version"]),
        usage_terms=str(dataset_cfg.get("usage_terms", "See the dataset source for usage terms.")),
        loader=loader,
    )
