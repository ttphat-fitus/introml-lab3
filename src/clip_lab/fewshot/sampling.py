"""Nested per-class sampling from the validation-excluded training pool."""

from dataclasses import dataclass

import numpy as np

from ..config import ConfigurationError
from .contracts import FeaturePartition, content_hash


@dataclass(frozen=True)
class ShotSample:
    k: int
    seed: int
    row_indices: tuple[int, ...]
    sample_ids: tuple[str, ...]
    partition_identity: str

    def as_dict(self) -> dict:
        return {"k": self.k, "seed": self.seed, "sample_ids": list(self.sample_ids),
                "partition_identity": self.partition_identity}

    @property
    def identity(self) -> str:
        # Row indices are a local lookup, not a semantic identity.
        return content_hash(self.as_dict())


def sample_k_shot(partition: FeaturePartition, class_names: tuple[str, ...], k: int, seed: int) -> ShotSample:
    partition.validate(len(class_names), "train_pool")
    if type(k) is not int or k < 1 or type(seed) is not int or seed < 0:
        raise ConfigurationError("k must be positive and seed must be a nonnegative integer")
    selected = []
    for label, name in enumerate(class_names):
        rows = sorted(np.flatnonzero(partition.targets == label).tolist(), key=partition.sample_ids.__getitem__)
        if len(rows) < k:
            raise ConfigurationError(f"Class {name!r} has {len(rows)} eligible examples; requested {k}")
        rng = np.random.default_rng(np.random.SeedSequence([seed, label]))
        selected.extend(np.asarray(rows)[rng.permutation(len(rows))[:k]].tolist())
    return ShotSample(k, seed, tuple(selected), tuple(partition.sample_ids[i] for i in selected), partition.identity)


def training_arrays(partition: FeaturePartition, sample: ShotSample) -> tuple[np.ndarray, np.ndarray]:
    if partition.split != "train_pool" or partition.identity != sample.partition_identity:
        raise ConfigurationError("Sample does not belong to this eligible training pool")
    if len(set(sample.sample_ids)) != len(sample.sample_ids):
        raise ConfigurationError("Sample has duplicate identities")
    lookup = {name: index for index, name in enumerate(partition.sample_ids)}
    try:
        rows = np.asarray([lookup[name] for name in sample.sample_ids], dtype=np.int64)
    except KeyError as exc:
        raise ConfigurationError(f"Sample ID missing from training pool: {exc}") from exc
    labels, counts = np.unique(partition.targets[rows], return_counts=True)
    if set(labels) != set(np.unique(partition.targets)) or not np.all(counts == sample.k):
        raise ConfigurationError("Sample must contain exactly k examples per class")
    return partition.features[rows].astype(np.float64), partition.targets[rows]
