import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from clip_lab.config import ConfigurationError
from clip_lab.fewshot.contracts import load_feature_bundle, save_feature_bundle
from clip_lab.fewshot.sampling import sample_k_shot, training_arrays
from fewshot_fixtures import synthetic_bundle


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.bundle = synthetic_bundle()

    def test_cache_roundtrip_and_optional_test_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as root:
            path = save_feature_bundle(self.bundle, root)
            manifest = json.loads(path.read_text())
            manifest["partitions"]["test"] = {"path": "not-present-test.npz"}
            path.write_text(json.dumps(manifest))
            loaded = load_feature_bundle(path)
            self.assertEqual(loaded.identity, self.bundle.identity)

    def test_partition_snapshot_is_immutable_and_identity_is_stable(self):
        original = self.bundle.train_pool.features.copy()
        partition = replace(self.bundle.train_pool, features=original)
        identity = partition.identity
        original[0] *= 2
        self.assertEqual(partition.identity, identity)
        np.testing.assert_array_equal(partition.features, self.bundle.train_pool.features)
        with self.assertRaises(ValueError): partition.features[0, 0] = 0
        with self.assertRaises(ValueError): partition.features.setflags(write=True)

    def test_cache_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = save_feature_bundle(self.bundle, root)
            np.savez(Path(root) / "train_pool.npz", features=self.bundle.train_pool.features[::-1],
                     targets=self.bundle.train_pool.targets, sample_ids=self.bundle.train_pool.sample_ids)
            with self.assertRaisesRegex(ConfigurationError, "Corrupt"):
                load_feature_bundle(path)

    def test_missing_metadata_overlap_duplicates_and_invalid_arrays(self):
        bundle = self.bundle
        missing = dict(bundle.metadata); missing.pop("preprocessing_sha256")
        duplicate_ids = (bundle.train_pool.sample_ids[0],) * len(bundle.train_pool.sample_ids)
        overlapping = (bundle.train_pool.sample_ids[0],) + bundle.validation.sample_ids[1:]
        nan = bundle.train_pool.features.copy(); nan[0, 0] = np.nan
        bad_cases = [replace(bundle, metadata=missing),
                     replace(bundle, validation=replace(bundle.validation, sample_ids=overlapping)),
                     replace(bundle, train_pool=replace(bundle.train_pool, sample_ids=duplicate_ids)),
                     replace(bundle, train_pool=replace(bundle.train_pool, features=nan)),
                     replace(bundle, train_pool=replace(bundle.train_pool, features=bundle.train_pool.features[:, :511])),
                     replace(bundle, train_pool=replace(bundle.train_pool, features=bundle.train_pool.features * 2)),
                     replace(bundle, train_pool=replace(bundle.train_pool, targets=bundle.train_pool.targets.astype(float)))]
        for bad in bad_cases:
            with self.subTest(bad=bad.metadata.get("dataset")), self.assertRaises(ConfigurationError):
                bad.validate()

    def test_revision_and_class_order_mismatch(self):
        for field, value in [("model", {"id": "other", "revision": "a" * 40}),
                             ("class_names", list(reversed(self.bundle.text.class_names))),
                             ("feature_space", "pre_projection_768")]:
            metadata = copy.deepcopy(self.bundle.metadata); metadata[field] = value
            with self.subTest(field=field), self.assertRaises(ConfigurationError):
                replace(self.bundle, metadata=metadata).validate()

    def test_nested_sampling_and_row_order_independence(self):
        bundle = self.bundle
        order = np.random.default_rng(33).permutation(len(bundle.train_pool.targets))
        reordered = replace(bundle.train_pool, features=bundle.train_pool.features[order],
                            targets=bundle.train_pool.targets[order],
                            sample_ids=tuple(bundle.train_pool.sample_ids[i] for i in order))
        for seed in [0, 1, 2, 3, 4]:
            largest = sample_k_shot(bundle.train_pool, bundle.text.class_names, 16, seed)
            for k in [1, 2, 4, 8, 16]:
                sample = sample_k_shot(bundle.train_pool, bundle.text.class_names, k, seed)
                other = sample_k_shot(reordered, bundle.text.class_names, k, seed)
                self.assertEqual(sample.sample_ids, other.sample_ids)
                self.assertEqual(sample.identity, other.identity)
                self.assertEqual(len(set(sample.sample_ids)), k * 3)
                self.assertFalse(set(sample.sample_ids) & set(bundle.validation.sample_ids))
                for label in range(3):
                    self.assertEqual(sample.sample_ids[label*k:(label+1)*k], largest.sample_ids[label*16:label*16+k])
                x, y = training_arrays(reordered, sample)
                np.testing.assert_array_equal(x, training_arrays(bundle.train_pool, sample)[0])
                np.testing.assert_array_equal(np.bincount(y), [k] * 3)

    def test_sampling_insufficient_class_and_validation_pool_fail(self):
        bundle = synthetic_bundle(training_per_class=15)
        with self.assertRaisesRegex(ConfigurationError, "15 eligible"):
            sample_k_shot(bundle.train_pool, bundle.text.class_names, 16, 0)
        with self.assertRaisesRegex(ConfigurationError, "train_pool"):
            sample_k_shot(bundle.validation, bundle.text.class_names, 1, 0)
