import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

from clip_lab.config import ConfigurationError
from clip_lab.fewshot.classifiers import FitError, fit_linear_probe, fit_sgd, mix_logits
from clip_lab.fewshot.sampling import sample_k_shot
from fewshot_fixtures import synthetic_bundle


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        self.bundle = synthetic_bundle()
        self.sample = sample_k_shot(self.bundle.train_pool, self.bundle.text.class_names, 2, 0)

    def test_probe_fits_only_sampled_training_and_aligns_classes(self):
        from sklearn.linear_model import LogisticRegression
        seen = []
        original = LogisticRegression.fit
        def capture(estimator, x, y):
            seen.append((x.copy(), y.copy()))
            return original(estimator, x, y)
        with patch.object(LogisticRegression, "fit", capture):
            head = fit_linear_probe(self.bundle.train_pool, self.sample, self.bundle.text.class_names, c=1)
        self.assertEqual(seen[0][0].shape, (6, 512))
        np.testing.assert_allclose(seen[0][0], self.bundle.train_pool.features[list(self.sample.row_indices)])
        scores = head.scores(self.bundle.validation.features)
        np.testing.assert_array_equal(scores.argmax(1), self.bundle.validation.targets)
        repeat = fit_linear_probe(self.bundle.train_pool, self.sample, self.bundle.text.class_names, c=1)
        self.assertEqual(head.identity, repeat.identity)

    def test_binary_probe_preserves_two_column_ranking(self):
        bundle = synthetic_bundle(classes=2)
        sample = sample_k_shot(bundle.train_pool, bundle.text.class_names, 2, 0)
        head = fit_linear_probe(bundle.train_pool, sample, bundle.text.class_names, c=1)
        self.assertEqual(head.scores(bundle.validation.features).shape, (8, 2))
        np.testing.assert_array_equal(head.scores(bundle.validation.features).argmax(1), bundle.validation.targets)

    def test_probe_failure_is_not_reported_as_success(self):
        with patch("clip_lab.fewshot.classifiers.LogisticRegression.fit", side_effect=ConvergenceWarning("forced nonconvergence")):
            with self.assertRaisesRegex(FitError, "did not converge"):
                fit_linear_probe(self.bundle.train_pool, self.sample, self.bundle.text.class_names, c=1)

    def test_text_initial_ranking_matches_zero_shot(self):
        head = fit_sgd(self.bundle.train_pool, self.sample, self.bundle.text, initialization="text",
                       learning_rate=0.1, regularization=0.01, steps=0)
        np.testing.assert_array_equal(head.scores(self.bundle.validation.features).argmax(1),
            (self.bundle.validation.features @ self.bundle.text.weights.T).argmax(1))

    def test_sgd_controls_replay_rng_and_frozen_text(self):
        text_before = self.bundle.text.weights.copy()
        torch_state = torch.random.get_rng_state().clone()
        numpy_state = np.random.get_state()
        heads = [fit_sgd(self.bundle.train_pool, self.sample, self.bundle.text, initialization=arm,
                         learning_rate=0.1, regularization=0.01) for arm in ("random", "text")]
        for key in ("learning_rate", "lambda", "steps", "momentum", "dtype", "device", "sample_identity", "seed"):
            self.assertEqual(heads[0].settings[key], heads[1].settings[key])
        self.assertNotEqual(heads[0].diagnostics["initial_weights_sha256"], heads[1].diagnostics["initial_weights_sha256"])
        for head in heads:
            self.assertLess(head.diagnostics["loss_trace"][-1]["loss"], head.diagnostics["loss_trace"][0]["loss"])
        again = fit_sgd(self.bundle.train_pool, self.sample, self.bundle.text, initialization="random",
                        learning_rate=0.1, regularization=0.01)
        self.assertEqual(again.identity, heads[0].identity)
        np.testing.assert_array_equal(text_before, self.bundle.text.weights)
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        after = np.random.get_state()
        np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])

    def test_mixture_endpoints_and_invalid_inputs(self):
        left = np.array([[0.8, 0.2, 0.1], [0.1, 0.2, 0.8]])
        right = np.array([[1, 9, 2], [1, 8, 4]], dtype=float)
        np.testing.assert_array_equal(mix_logits(left, right, alpha=0, beta=100).argmax(1), left.argmax(1))
        np.testing.assert_array_equal(mix_logits(left, right, alpha=1, beta=10), right)
        for alpha, beta in [(-0.1, 1), (1.1, 1), (0.5, 0), (0.5, float('nan'))]:
            with self.assertRaises(ConfigurationError): mix_logits(left, right, alpha=alpha, beta=beta)
        with self.assertRaises(ConfigurationError): mix_logits(left, right[:, :2], alpha=0.5, beta=1)
