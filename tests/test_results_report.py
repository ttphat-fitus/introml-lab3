import tempfile
import unittest
from pathlib import Path

from clip_lab.results_report import (
    H1, H2, comparison_tables, group_scores, percent, pp, read_csv, read_stats_csv,
    replace_blocks, verdict,
)


class ResultsReportTests(unittest.TestCase):
    def test_h1_labels_each_datasets_primary_metric(self):
        metrics = {"oxford_iiit_pet": "mean_per_class_accuracy", "cifar10": "top1_accuracy"}
        stats = {
            "mean_delta": "0.02", "delta_seed_ci_low": "0.01", "delta_seed_ci_high": "0.03",
            "n_seeds": "1", "seeds_other_better": "1", "seeds_significant_other_better": "1",
        }
        run = {"mcnemar_p_holm": "0.01", "significant_holm": "True", "delta": "0.02"}
        summary = {}
        per_seed = {}
        for dataset, metric in metrics.items():
            for reference, other in (H1, *H2, ("zero_shot", "linear_probe")):
                key = (dataset, "1", reference, other, metric)
                summary[key] = stats
                per_seed[(*key, "0")] = run

        h1 = comparison_tables(metrics, ("1",), ("0",), summary, per_seed, "95%")["h1"]
        self.assertIn("| Dataset | Metric | k |", h1)
        self.assertIn("| Oxford-IIIT Pet | mean per-class accuracy | 1 |", h1)
        self.assertIn("| CIFAR-10 | top-1 accuracy | 1 |", h1)

    def test_stats_csv_rejects_metric_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = Path("stats.csv")
            (root / path).write_text(
                "dataset,metric\noxford_iiit_pet,mean_per_class_accuracy\noxford_iiit_pet,top1_accuracy\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "stats.csv.*oxford_iiit_pet.*top1_accuracy.*mean_per_class_accuracy"):
                read_stats_csv(root, path, {"oxford_iiit_pet": "mean_per_class_accuracy"})

    def test_group_scores_by_arm_and_primary_metric(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = Path("test.csv")
            (root / path).write_text(
                "dataset,method,arm,k,seed,top1_accuracy,mean_per_class_accuracy\n"
                "pet,init,text_init_sgd,1,0,0.83,0.80\n"
                "pet,init,random_init_sgd,1,0,0.66,0.61\n"
                "pet,init,text_init_sgd,1,1,0.78,0.75\n"
                "pet,init,random_init_sgd,1,1,0.72,0.69\n",
                encoding="utf-8",
            )
            scores = group_scores(read_csv(root, path), {"pet": "mean_per_class_accuracy"})
        self.assertEqual(scores, {
            ("pet", "text_init_sgd", "1"): {"0": 0.80, "1": 0.75},
            ("pet", "random_init_sgd", "1"): {"0": 0.61, "1": 0.69},
        })

    def test_fraction_conversion(self):
        self.assertEqual(percent(0.8982), "89.82%")
        self.assertEqual(pp(0.00404), "+0.40 pp")
        self.assertEqual(pp(-0.1712), "-17.12 pp")

    def test_verdict_rule(self):
        cases = [
            ((0.001, 0.02, 4, 0), "helps"),
            ((-0.02, -0.001, 0, 4), "hurts"),
            ((0, 0.02, 5, 0), "no clear effect"),
            ((-0.02, 0, 0, 5), "no clear effect"),
            ((0.001, 0.02, 3, 0), "no clear effect"),
            ((-0.02, -0.001, 0, 3), "no clear effect"),
            ((0.001, 0.02, 0, 5), "no clear effect"),
            ((-0.02, 0.02, 5, 0), "no clear effect"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(verdict(*args), expected)

    def test_replace_blocks_is_idempotent_and_preserves_surroundings(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=newline):
                report = newline.join(("intro", "<!-- BEGIN R24:h1 -->", "stale",
                                       "<!-- END R24:h1 -->", "after", ""))
                tables = {"h1": "| Metric |\n| --- |"}
                expected = report.replace("stale", newline.join(("", "| Metric |", "| --- |", "")))
                self.assertEqual(replace_blocks(report, tables), expected)
                self.assertEqual(replace_blocks(expected, tables), expected)

    def test_missing_and_duplicate_markers_are_errors(self):
        for report in ("<!-- BEGIN R24:h1 -->\n",
                       "<!-- BEGIN R24:h1 -->\n<!-- BEGIN R24:h1 -->\n<!-- END R24:h1 -->\n"):
            with self.subTest(report=report), self.assertRaisesRegex(ValueError, "R24:h1 requires exactly one"):
                replace_blocks(report, {"h1": "table"})


if __name__ == "__main__":
    unittest.main()
