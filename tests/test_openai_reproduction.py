import unittest

import numpy as np

from clip_lab.config import ConfigurationError
from clip_lab.openai_reproduction import _RunningDifference, ensemble_class_weights, paired_comparison


class EnsembleTests(unittest.TestCase):
    def test_normalizes_each_prompt_before_averaging(self):
        vectors = {"a cat": [3.0, 0.0], "the cat": [0.0, 1.0], "a dog": [0.0, 2.0], "the dog": [0.0, 5.0]}
        weights = ensemble_class_weights(lambda texts: np.array([vectors[t] for t in texts]),
                                         [["a cat", "the cat"], ["a dog", "the dog"]])
        # Unnormalized averaging would favour the larger [3, 0] vector; normalized averaging is 45 degrees.
        np.testing.assert_allclose(weights[0], [2 ** -0.5, 2 ** -0.5], atol=1e-6)
        np.testing.assert_allclose(weights[1], [0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(weights, axis=1), 1.0, atol=1e-6)

    def test_rejects_ragged_prompt_sets(self):
        with self.assertRaises(ConfigurationError):
            ensemble_class_weights(lambda texts: np.ones((len(texts), 2)), [["a"], ["b", "c"]])


class PairedComparisonTests(unittest.TestCase):
    def test_counts_discordant_pairs(self):
        targets = np.array([0, 0, 1, 1, 1])
        reference = np.array([0, 1, 1, 1, 0])
        other = np.array([0, 0, 0, 1, 0])
        result = paired_comparison(targets, reference, other)
        self.assertEqual(result["only_reference_correct"], 1)
        self.assertEqual(result["only_other_correct"], 1)
        self.assertAlmostEqual(result["prediction_agreement"], 0.6)
        self.assertAlmostEqual(result["accuracy_delta_other_minus_reference"], 0.0)
        self.assertAlmostEqual(result["exact_mcnemar_p_two_sided"], 1.0)

    def test_identical_predictions_have_no_discordance(self):
        labels = np.array([0, 1, 2])
        result = paired_comparison(labels, labels, labels)
        self.assertEqual(result["exact_mcnemar_p_two_sided"], 1.0)
        self.assertEqual(result["prediction_agreement"], 1.0)

    def test_exact_mcnemar_matches_binomial_tail(self):
        targets = np.zeros(10, dtype=int)
        reference = np.zeros(10, dtype=int)
        other = np.array([1] * 8 + [0] * 2)  # 8 discordant pairs, all favouring the reference
        self.assertAlmostEqual(paired_comparison(targets, reference, other)["exact_mcnemar_p_two_sided"], 2 / 2 ** 8)


class RunningDifferenceTests(unittest.TestCase):
    def test_accumulates_over_batches(self):
        tracker = _RunningDifference()
        tracker.update(np.zeros((2, 2)), np.array([[0.0, 1.0], [0.0, 0.0]]))
        tracker.update(np.zeros(4), np.array([0.0, 0.0, 0.0, 3.0]))
        self.assertEqual(tracker.summary(), {"max_abs": 3.0, "mean_abs": 0.5})


if __name__ == "__main__":
    unittest.main()
