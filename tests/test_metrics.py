import unittest
import numpy as np
from clip_lab.metrics import classification_metrics


class TestMetrics(unittest.TestCase):
    def test_mean_per_class_accuracy_imbalanced(self):
        targets = np.array([0] * 90 + [1] * 10)
        scores = np.zeros((100, 2), dtype=np.float32)
        scores[:, 0] = 1.0

        res = classification_metrics(targets, scores, ["class_a", "class_b"])
        self.assertTrue(np.isclose(res["top1_accuracy"], 0.90))
        self.assertTrue(np.isclose(res["mean_per_class_accuracy"], 0.50))


if __name__ == "__main__":
    unittest.main()