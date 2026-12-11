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
from torchvision.datasets import CIFAR10, ImageFolder, OxfordIIITPet
from torchvision.datasets.folder import default_loader

from .config import ConfigurationError, configured_path

# train_pool and validation both come from official train; test is the official test split.
SPLITS = ("train_pool", "validation", "test")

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
    if split not in SPLITS:
        raise ConfigurationError(f"split must be one of {SPLITS}")
    from_official_train = split in {"train_pool", "validation"}

    dataset_cfg = config
    cache_root = configured_path(dataset_cfg.get("data_dir", "data/cache/torchvision"))
    is_image_folder = dataset_cfg.get("loader") == "image_folder"
    if name == "cifar10":
        source_split = "train" if from_official_train else "test"
    elif name == "oxford_iiit_pet":
        source_split = "trainval" if from_official_train else "test"
    elif is_image_folder:
        source_split = "train" if from_official_train else "test"
    else:
        raise ConfigurationError(f"Unsupported dataset '{name}'")

    try:
        if is_image_folder:
            root_subdir = dataset_cfg.get("image_folder", {}).get("root_subdir", "")
            dataset = make_cub_split(cache_root / root_subdir, source_split)
        else:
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
        # Validation is computed exactly as before, so earlier results stay valid.
        _, validation = train_test_split(
            all_indices,
            test_size=fraction,
            random_state=seed,
            stratify=all_targets,
        )
        validation = np.sort(validation.astype(np.int64))
        if split == "validation":
            selected = validation
        else:
            # train_pool = official train minus validation (np.setdiff1d returns sorted values).
            selected = np.setdiff1d(all_indices, validation).astype(np.int64)

    source_selected_targets = all_targets[selected]
    mapped_targets = np.asarray([source_target_map[int(label)] for label in source_selected_targets], dtype=np.int64)
    if is_image_folder:
        item_ids = [f"{name}:{dataset.item_ids[int(index)]}" for index in selected]
    elif name == "oxford_iiit_pet":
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



def read_split_flags(dataset_root):
    """Read the official CUB train/test split.

    images.txt:           "<id> <relative path>"
    train_test_split.txt: "<id> <1 if train, 0 if test>"
    The two files are joined on the id column (not by line order).
    Returns {relative path: True if the image is in the train split}.
    """
    def read_pairs(filename):
        result = {}
        path = Path(dataset_root) / filename
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) < 1:
                raise ValueError(f"Invalid CUB metadata at {filename}:{number}")
            image_id = int(parts[0])
            if image_id in result:
                raise ValueError(f"Duplicate image ID in {filename}: {image_id}")
            result[image_id] = parts[1]
        if not result:
            raise ValueError(f"Empty CUB metadata: {filename}")
        return result

    id_to_path = read_pairs("images.txt")
    id_to_flag = read_pairs("train_test_split.txt")
    if id_to_path.keys() != id_to_flag.keys():
        raise ValueError("CUB images.txt and train_test_split.txt must contain identical image IDs")
    if len(set(id_to_path.values())) != len(id_to_path):
        raise ValueError("Duplicate image path in CUB images.txt")
    if any(flag not in {"0", "1"} for flag in id_to_flag.values()):
        raise ValueError("CUB split flags must be exactly 0 or 1")
    for path in id_to_path.values():
        relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts or "\\" in path or len(relative.parts) != 2:
            raise ValueError(f"Invalid CUB relative image path: {path}")
    return {path: id_to_flag[image_id] == "1" for image_id, path in id_to_path.items()}


def build_samples(ds, flags, images_root, want_train):
    """Filter ds.samples, keeping only the images of one split.

    Returns [(absolute path, label), ...]. An image that is on disk but not in
    the official list raises an error instead of being silently skipped.
    """
    images_root = Path(images_root)
    present = {Path(path).relative_to(images_root).as_posix() for path, _ in ds.samples}
    missing = set(flags) - present
    if missing:
        raise ValueError(f"Missing official CUB images: {sorted(missing)[:5]}")
    result = []
    for abs_path, label in ds.samples:
        rel = Path(abs_path).relative_to(images_root).as_posix()
        if rel not in flags:
            raise ValueError(f"Image not in the official list: {rel}")
        if flags[rel] == want_train:
            result.append((abs_path, label))
    return result


class CubSplit(Dataset):
    """One split of CUB-200-2011, with the same interface load_benchmark needs.

    Stores only paths; images are opened in __getitem__ (lazy loading).
    """

    def __init__(self, images_root, samples, classes):
        self.images_root = Path(images_root)
        self.samples = samples
        self.classes = classes
        self.targets = [label for path, label in samples]
        # Relative path without extension, e.g. "001.Black_footed_Albatross/Black_Footed_Albatross_0007_796138".
        self.item_ids = [
            Path(path).relative_to(self.images_root).with_suffix("").as_posix()
            for path, label in samples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = default_loader(path)  # always returns RGB, including for grayscale images
        return image, label


def clean_class_name(folder_name):
    """'001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    m = re.fullmatch(r"^\d+\.(.+)$", folder_name)
    if m is None:
        raise ValueError(f"Class folder name does not match 'NNN.Class_name': {folder_name!r}")
    return m.group(1).replace("_", " ")


def make_cub_split(dataset_root, split):
    """Create the "train" or "test" split of CUB; .classes holds the cleaned class names."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    dataset_root = Path(dataset_root)
    images_root = dataset_root / "images"
    ds = ImageFolder(str(images_root))
    flags = read_split_flags(dataset_root)
    want_train = (split == "train")
    samples = build_samples(ds, flags, images_root, want_train)
    labels = [clean_class_name(c) for c in ds.classes]
    return CubSplit(images_root, samples, labels)
