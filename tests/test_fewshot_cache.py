"""R13 cache to R14–R17 integration, without network or official-test access."""

import tempfile
from unittest.mock import patch

import numpy as np

from clip_lab.config import ConfigurationError
from clip_lab.features import get_features
from clip_lab.fewshot.cache import prepare_feature_bundle
from clip_lab.fewshot.classifiers import fit_linear_probe, fit_sgd, mix_logits
from clip_lab.fewshot.contracts import TextClassifier, load_feature_bundle, save_feature_bundle
from clip_lab.fewshot.sampling import sample_k_shot
from clip_lab.fewshot.selection import load_protocol

from test_datasets import FakeCubTestCase
from test_features import FakeClip, MODEL, _unit_vector


class TestFewshotCache(FakeCubTestCase):
    def setUp(self):
        super().setUp()
        self.cfg = self.config(model=MODEL)
        self.protocol = load_protocol()
        self.protocol["validation_fraction"] = self.cfg["validation_fraction"]
        self.protocol["primary_metrics"]["fake_cub"] = "top1_accuracy"
        self.protocol["starting_prompts"]["fake_cub"] = {"strategy_id": "fixture"}
        self.text = TextClassifier(np.stack([_unit_vector(name.encode()) for name in self.cfg["class_names"]]),
                                   tuple(self.cfg["class_names"]), MODEL,
                                   {"strategy_id": "fixture", "rendered_prompts": [[name] for name in
                                                                                 self.cfg["class_names"]]})

    def test_cache_roundtrip_and_heads_never_read_official_test(self):
        def selection_only(config, split, **kwargs):
            self.assertIn(split, ("train_pool", "validation"))
            return get_features(config, split, **kwargs)

        with patch("clip_lab.fewshot.cache.starting_text_classifier", return_value=self.text), \
                patch("clip_lab.fewshot.cache.get_features", side_effect=selection_only) as cached:
            bundle = prepare_feature_bundle(self.cfg, self.protocol, cache_root=self.data_dir / "features",
                                            model=FakeClip())
        self.assertEqual([call.args[1] for call in cached.call_args_list], ["train_pool", "validation"])
        self.assertEqual(len(bundle.train_pool.sample_ids), 12)
        self.assertEqual(len(bundle.validation.sample_ids), 6)
        self.assertFalse(set(bundle.train_pool.sample_ids) & set(bundle.validation.sample_ids))
        with tempfile.TemporaryDirectory() as output:
            manifest = save_feature_bundle(bundle, output)
            restored = load_feature_bundle(manifest)
            self.assertEqual(restored.identity, bundle.identity)
        sample = sample_k_shot(restored.train_pool, restored.text.class_names, 1, 0)
        probe = fit_linear_probe(restored.train_pool, sample, restored.text.class_names, c=1)
        adapted = fit_sgd(restored.train_pool, sample, restored.text, initialization="text",
                          learning_rate=.1, regularization=.01)
        cosines = restored.validation.features @ restored.text.weights.T
        scores = mix_logits(cosines, probe.scores(restored.validation.features), alpha=.5, beta=10)
        self.assertEqual(scores.shape, (6, 3))
        self.assertTrue(np.isfinite(adapted.scores(restored.validation.features)).all())

    def test_unreviewed_prompt_and_split_mismatch_fail_before_loading_encoder(self):
        with patch("clip_lab.fewshot.cache.ClipModel") as encoder:
            self.protocol["starting_prompts"]["fake_cub"]["strategy_id"] = None
            with self.assertRaisesRegex(ConfigurationError, "R12"):
                prepare_feature_bundle(self.cfg, self.protocol)
            self.cfg["seed"] = 7
            with self.assertRaisesRegex(ConfigurationError, "protocol"):
                prepare_feature_bundle(self.cfg, self.protocol)
            encoder.assert_not_called()
