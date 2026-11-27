"""Tests for the R13 feature cache, on fake CUB data and a fake encoder (no downloads).

Each test maps to the R13 issue:
  - extract and save per dataset/split/revision (.npy)
  - read back if it exists, and check the item_ids order matches
  - the cache folder is ignored by git
"""

import hashlib
import subprocess
import unittest

import numpy as np
import yaml
from PIL import Image

from clip_lab.config import ConfigurationError, repository_root
from clip_lab.datasets import load_benchmark
from clip_lab.features import cache_dir, get_features, main

from test_datasets import FakeCubTestCase

REVISION = "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f"
MODEL = {"id": "sentence-transformers/clip-ViT-B-32", "revision": REVISION}


def _unit_vector(key: bytes) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    vector = np.random.default_rng(seed).normal(size=512)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


class FakeClip:
    """Same interface as ClipModel; a deterministic vector per image instead of a real network."""

    model_id, device = MODEL["id"], "cpu"

    def __init__(self, revision=REVISION):
        self.revision = revision
        self.images_seen = 0

    def encode_images(self, images, *, batch_size=64):
        self.images_seen += len(images)
        return np.stack([_unit_vector(image.tobytes()) for image in images])

    def preprocessing_metadata(self):
        return {"image_processor": "fake unit vectors", "normalize_embeddings": True}


class TestFeatureCache(FakeCubTestCase):

    def setUp(self):
        super().setUp()
        # The shared fake CUB repeats pixel values across classes; give every image its own
        # value so a row swapped between classes cannot go unnoticed.
        for number, path in enumerate(sorted((self.root / "images").rglob("*.jpg"))):
            Image.new("L", (8, 8), color=number * 8).save(path)
        self.cfg = self.config(model=MODEL)
        self.cache_root = self.data_dir / "features"

    def get(self, split, model=None, **overrides):
        return get_features(self.config(model=MODEL, **overrides), split,
                            model=model or FakeClip(), cache_root=self.cache_root)

    # --- extract and save per dataset/split/revision ---

    def test_files_are_saved_per_dataset_split_revision(self):
        self.get("train_pool")
        folder = self.cache_root / "fake_cub" / REVISION
        self.assertEqual(cache_dir(self.cfg, self.cache_root), folder)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["train_pool_features.npy", "train_pool_item_ids.npy", "train_pool_manifest.json",
                          "train_pool_targets.npy"])

    def test_shapes_and_counts(self):
        for split, count in {"train_pool": 12, "validation": 6, "test": 12}.items():
            result = self.get(split)
            self.assertEqual(result.features.shape, (count, 512))
            self.assertEqual(result.features.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(result.features, axis=1), 1.0, atol=1e-5)

    def test_features_line_up_with_ids_and_labels(self):
        # Re-encoding the image behind an item_id must give back exactly its row.
        result = self.get("train_pool")
        source = load_benchmark(self.cfg, "train_pool")
        images = [image for batch, _, _ in source.loader for image in batch]
        for row, (item_id, target) in enumerate(zip(result.item_ids, result.targets)):
            index = source.item_ids.index(item_id)
            self.assertEqual(target, source.targets[index])
            np.testing.assert_array_equal(result.features[row], _unit_vector(images[index].tobytes()))

    def test_another_revision_gets_its_own_folder(self):
        other = "0" * 40
        self.get("test")
        result = get_features(self.config(model={**MODEL, "revision": other}), "test",
                              model=FakeClip(other), cache_root=self.cache_root)
        self.assertFalse(result.from_cache)
        self.assertTrue((self.cache_root / "fake_cub" / other / "test_features.npy").exists())

    def test_model_revision_must_match_config(self):
        with self.assertRaises(ConfigurationError):
            self.get("test", model=FakeClip("f" * 40))

    # --- read back if it exists, check item_ids order ---

    def test_second_call_reads_cache_without_encoding(self):
        first = self.get("validation")
        model = FakeClip()
        second = self.get("validation", model=model)
        self.assertFalse(first.from_cache)
        self.assertTrue(second.from_cache)
        self.assertEqual(model.images_seen, 0)
        np.testing.assert_array_equal(first.features, second.features)
        self.assertEqual(first.item_ids, second.item_ids)

    def test_cache_from_another_split_order_is_rejected(self):
        self.get("train_pool")
        # seed=7 picks a different validation set, so the train_pool item_ids differ from the cache.
        with self.assertRaisesRegex(ConfigurationError, "item_ids"):
            self.get("train_pool", seed=7)

    def test_reordered_cache_is_rejected(self):
        self.get("test")
        path = cache_dir(self.cfg, self.cache_root) / "test_item_ids.npy"
        np.save(path, np.load(path)[::-1])
        with self.assertRaisesRegex(ConfigurationError, "item_ids"):
            self.get("test")

    def test_incomplete_cache_is_rejected(self):
        self.get("test")
        (cache_dir(self.cfg, self.cache_root) / "test_targets.npy").unlink()
        with self.assertRaises(ConfigurationError):
            self.get("test")

    def test_normalized_feature_row_swap_is_detected(self):
        self.get("train_pool")
        path = cache_dir(self.cfg, self.cache_root) / "train_pool_features.npy"
        values = np.load(path, allow_pickle=False)
        values[[0, 1]] = values[[1, 0]]
        np.save(path, values, allow_pickle=False)
        with self.assertRaisesRegex(ConfigurationError, "features content hash"):
            self.get("train_pool")

    def test_model_id_and_dataset_version_invalidate_cache(self):
        self.get("validation")
        for overrides in ({"model": {**MODEL, "id": "different/clip"}}, {"version": "2"}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ConfigurationError, "identity"):
                get_features(self.config(**{**{"model": MODEL}, **overrides}), "validation",
                             cache_root=self.cache_root)

    def test_encoder_model_id_must_match_before_extraction(self):
        model = FakeClip()
        model.model_id = "different/clip"
        with self.assertRaisesRegex(ConfigurationError, "ID/revision"):
            self.get("train_pool", model=model)
        self.assertEqual(model.images_seen, 0)

    def test_processor_change_is_rejected(self):
        self.get("validation")
        model = FakeClip()
        model.preprocessing_metadata = lambda: {"image_processor": "different crop"}
        with self.assertRaisesRegex(ConfigurationError, "preprocessing"):
            self.get("validation", model=model)

    def test_legacy_cache_requires_regeneration(self):
        self.get("validation")
        (cache_dir(self.cfg, self.cache_root) / "validation_manifest.json").unlink()
        with self.assertRaisesRegex(ConfigurationError, "Legacy cache"):
            self.get("validation")

    # --- command line ---

    def test_command_line_reads_existing_cache(self):
        config_path = self.data_dir / "fake_cub.yaml"
        config_path.write_text(yaml.safe_dump(self.cfg))
        # Pre-build with the fake model, then the CLI must only read (no real model download).
        for split in ("train_pool", "validation", "test"):
            self.get(split)
        self.assertEqual(main(["--config", str(config_path), "--cache-root", str(self.cache_root)]), 0)

    # --- cache folder is ignored by git ---

    def test_cache_folder_is_gitignored(self):
        if not (repository_root() / ".git").exists():
            self.skipTest("not a git checkout")
        probe = "data/cache/features/cifar10/" + REVISION + "/test_features.npy"
        result = subprocess.run(["git", "check-ignore", "-q", probe], cwd=repository_root())
        self.assertEqual(result.returncode, 0, f"{probe} would be committed")


if __name__ == "__main__":
    unittest.main()
