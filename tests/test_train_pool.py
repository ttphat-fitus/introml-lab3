"""Tests for the train_pool split (R13): the few-shot pool must be official train minus validation."""

import unittest

import numpy as np

from clip_lab.config import ConfigurationError
from clip_lab.datasets import load_benchmark

from test_datasets import FakeCubTestCase


class TestTrainPool(FakeCubTestCase):

    def load_all(self, **overrides):
        config = self.config(**overrides)
        return {split: load_benchmark(config, split) for split in ("train_pool", "validation", "test")}

    def test_sizes(self):
        # Fake CUB: 3 classes x 6 official-train images; validation takes 1/3 -> 2 per class.
        parts = self.load_all()
        self.assertEqual(len(parts["validation"].targets), 6)
        self.assertEqual(len(parts["train_pool"].targets), 12)
        self.assertEqual(np.bincount(parts["train_pool"].targets).tolist(), [4, 4, 4])

    def test_train_pool_and_validation_never_share_an_image(self):
        parts = self.load_all()
        self.assertEqual(set(parts["train_pool"].item_ids) & set(parts["validation"].item_ids), set())

    def test_train_pool_plus_validation_is_exactly_official_train(self):
        parts = self.load_all()
        together = sorted(parts["train_pool"].split_indices + parts["validation"].split_indices)
        self.assertEqual(together, list(range(18)))

    def test_train_pool_never_touches_test(self):
        parts = self.load_all()
        self.assertEqual(set(parts["train_pool"].item_ids) & set(parts["test"].item_ids), set())

    def test_validation_unchanged_by_adding_train_pool(self):
        alone = load_benchmark(self.config(), "validation")
        parts = self.load_all()
        self.assertEqual(alone.item_ids, parts["validation"].item_ids)

    def test_split_follows_seed(self):
        first = load_benchmark(self.config(), "train_pool")
        other_seed = load_benchmark(self.config(seed=7), "train_pool")
        self.assertNotEqual(first.item_ids, other_seed.item_ids)

    def test_unknown_split_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            load_benchmark(self.config(), "train")


if __name__ == "__main__":
    unittest.main()