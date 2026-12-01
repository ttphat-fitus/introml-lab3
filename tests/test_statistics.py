import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import binom, t

from clip_lab.config import ConfigurationError
from clip_lab.metrics import (bootstrap_ci, holm_bonferroni, mcnemar_test, metric_from_predictions,
                              paired_bootstrap_delta, seed_mean_ci)
from clip_lab.predictions import write_predictions
from clip_lab.statistics import ablation_statistics, fewshot_statistics, prompt_statistics

CLASSES = [f"c{i}" for i in range(10)]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def labels(n=400, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, len(CLASSES), n)
    return truth


def noisy(truth, accuracy, seed):
    rng = np.random.default_rng(seed)
    wrong = rng.random(truth.size) > accuracy
    return np.where(wrong, (truth + 1) % len(CLASSES), truth)


class StatisticFunctionTests(unittest.TestCase):
    def test_metric_from_predictions_matches_definitions(self):
        truth = np.array([0] * 90 + [1] * 10)
        predicted = np.zeros(100, dtype=int)
        self.assertAlmostEqual(metric_from_predictions(truth, predicted), 0.9)
        self.assertAlmostEqual(metric_from_predictions(truth, predicted, "mean_per_class_accuracy"), 0.5)
        with self.assertRaises(ValueError):
            metric_from_predictions(truth, predicted, "macro_f1")

    def test_bootstrap_is_deterministic_and_brackets_point(self):
        truth = labels(); predicted = noisy(truth, 0.8, 1)
        for metric in ("top1_accuracy", "mean_per_class_accuracy"):
            first = bootstrap_ci(truth, predicted, metric=metric, n_resamples=2000, seed=3)
            self.assertEqual(first, bootstrap_ci(truth, predicted, metric=metric, n_resamples=2000, seed=3))
            self.assertLess(first["low"], first["point"]); self.assertGreater(first["high"], first["point"])
            self.assertEqual(first["point"], metric_from_predictions(truth, predicted, metric))

    def test_bootstrap_width_shrinks_with_more_examples(self):
        small, large = labels(200, 1), labels(5000, 1)
        width = lambda y: (lambda r: r["high"] - r["low"])(bootstrap_ci(y, noisy(y, 0.7, 2), n_resamples=2000))
        self.assertLess(width(large), width(small))

    def test_top1_bootstrap_matches_binomial_standard_error(self):
        truth = labels(4000, 5); predicted = noisy(truth, 0.75, 6)
        ci = bootstrap_ci(truth, predicted, n_resamples=4000)
        se = np.sqrt(ci["point"] * (1 - ci["point"]) / truth.size)
        self.assertAlmostEqual((ci["high"] - ci["low"]) / 2, 1.96 * se, delta=0.15 * 1.96 * se)

    def test_identical_models_have_zero_delta_and_unit_p(self):
        truth = labels(); predicted = noisy(truth, 0.6, 1)
        delta = paired_bootstrap_delta(truth, predicted, predicted, n_resamples=500)
        self.assertEqual((delta["delta_other_minus_reference"], delta["low"], delta["high"]), (0.0, 0.0, 0.0))
        self.assertEqual(mcnemar_test(truth, predicted, predicted)["exact_mcnemar_p_two_sided"], 1.0)

    def test_paired_delta_equals_metric_difference_for_both_metrics(self):
        truth = labels(); a = noisy(truth, 0.6, 1); b = noisy(truth, 0.8, 2)
        for metric in ("top1_accuracy", "mean_per_class_accuracy"):
            result = paired_bootstrap_delta(truth, a, b, metric=metric, n_resamples=1000)
            expected = metric_from_predictions(truth, b, metric) - metric_from_predictions(truth, a, metric)
            self.assertAlmostEqual(result["delta_other_minus_reference"], expected)
            self.assertGreater(result["low"], 0)

    def test_mcnemar_matches_hand_computed_binomial_tail(self):
        truth = np.zeros(12, dtype=int)
        reference = np.array([0] * 2 + [1] * 10)          # correct on the first 2
        other = np.array([1] * 2 + [0] * 7 + [1] * 3)      # correct on 7 others: b=2, c=7
        result = mcnemar_test(truth, reference, other)
        self.assertEqual((result["only_reference_correct"], result["only_other_correct"]), (2, 7))
        self.assertAlmostEqual(result["exact_mcnemar_p_two_sided"], 2 * binom.cdf(2, 9, 0.5))

    def test_seed_mean_ci_matches_student_t(self):
        values = [0.71, 0.74, 0.69, 0.73, 0.72]
        result = seed_mean_ci(values)
        low, high = t.interval(0.95, 4, loc=np.mean(values), scale=np.std(values, ddof=1) / np.sqrt(5))
        self.assertAlmostEqual(result["low"], low); self.assertAlmostEqual(result["high"], high)
        self.assertIsNone(seed_mean_ci([0.5])["low"])

    def test_holm_matches_hand_example(self):
        self.assertEqual(holm_bonferroni([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])
        with self.assertRaises(ValueError):
            holm_bonferroni([1.5])

    def test_rejects_misaligned_inputs(self):
        with self.assertRaises(ValueError):
            mcnemar_test([0, 1], [0, 1, 1], [0, 1])
        with self.assertRaises(ValueError):
            bootstrap_ci([0, 1], [0.0, 1.0])


def write_result(directory, stem, ids, truth, predicted, **fields):
    artifact = write_predictions(directory / f"{stem}.predictions.jsonl", ids, truth, predicted, CLASSES)
    record = {"split": "test", **fields, "prediction_artifact": artifact}
    (directory / f"{stem}.json").write_text(json.dumps(record))
    return record


class StatisticsPipelineTests(unittest.TestCase):
    def test_fewshot_statistics_on_synthetic_grid(self):
        truth = labels(300, 9); ids = [f"cifar10:test:{i:05d}" for i in range(truth.size)]
        accuracy = {"linear_probe": 0.6, "text_init_sgd": 0.75, "random_init_sgd": 0.55, "logit_mix": 0.7}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); test = root / "cifar10" / "test"; test.mkdir(parents=True)
            write_result(test, "zero_shot_k0", ids, truth, noisy(truth, 0.65, 0), arm="zero_shot", k=0, seed=None)
            for k in (1, 2):
                for seed in range(3):
                    for index, (arm, acc) in enumerate(accuracy.items()):
                        write_result(test, f"{arm}_k{k}_s{seed}", ids, truth,
                                     noisy(truth, acc, 100 * k + 10 * seed + index), arm=arm, k=k, seed=seed)
            paths = fewshot_statistics(root, datasets=["cifar10"], n_resamples=300)
            per_seed = read_csv(paths["per_seed"])
            summary = read_csv(paths["summary"])
            rows = read_csv(paths["rows"])
        self.assertEqual(len(rows), 1 + 2 * 3 * 4)
        self.assertEqual(len(per_seed), 2 * 3 * 7)          # k × seed × comparisons
        self.assertTrue(all(float(row["mcnemar_p_holm"]) >= float(row["mcnemar_p"]) for row in per_seed))
        key = next(r for r in summary if r["k"] == "2" and r["reference"] == "random_init_sgd")
        self.assertEqual(key["n_seeds"], "3")
        self.assertGreater(float(key["mean_delta"]), 0.1)
        self.assertEqual(key["seeds_significant_other_better"], "3")

    def test_prompt_statistics_marks_aggregate_only_results(self):
        truth = labels(200, 2); ids = [f"pet:test:{i}" for i in range(truth.size)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = write_result(root, "final_baseline", ids, truth, noisy(truth, 0.6, 1), prompt={"id": "paper"})
            chosen = write_result(root, "final_selected", ids, truth, noisy(truth, 0.8, 2), prompt={"id": "ensemble"})
            (root / "final_new.json").write_text(json.dumps({"dataset": "oxford_iiit_pet", "baseline": base,
                                                             "selected": chosen}))
            (root / "final_old.json").write_text(json.dumps({"dataset": "cifar10", "baseline": {"prompt": {"id": "a"}},
                                                             "selected": {"prompt": {"id": "b"}}}))
            path = prompt_statistics([root / "final_new.json", root / "final_old.json"], output=root / "out.csv",
                                     n_resamples=300)
            rows = read_csv(path)
        new, old = rows
        self.assertEqual((new["reference"], new["other"], new["metric"]), ("paper", "ensemble", "mean_per_class_accuracy"))
        self.assertEqual(new["paired_data_status"], "available")
        self.assertLess(float(new["mcnemar_p"]), 0.05)
        self.assertTrue(old["paired_data_status"].startswith("unavailable"))
        self.assertEqual(old["mcnemar_p"], "")

    def test_ablation_statistics_on_synthetic_grid(self):
        truth = labels(300, 11); ids = [f"cifar10:test:{i:05d}" for i in range(truth.size)]
        full_accuracy = {"linear_probe": 0.55, "text_init_sgd": 0.75, "random_init_sgd": 0.6, "logit_mix": 0.8}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = root / "full" / "cifar10" / "test"; full.mkdir(parents=True)
            fixed = root / "fixed" / "cifar10" / "test"; fixed.mkdir(parents=True)
            write_result(full, "zero_shot_k0", ids, truth, noisy(truth, 0.7, 0), arm="zero_shot", k=0, seed=None)
            for k in (1, 2):
                for seed in range(3):
                    for index, (arm, acc) in enumerate(full_accuracy.items()):
                        write_result(full, f"{arm}_k{k}_s{seed}", ids, truth,
                                     noisy(truth, acc, 100 * k + 10 * seed + index), arm=arm, k=k, seed=seed)
                    write_result(fixed, f"logit_mix_k{k}_s{seed}", ids, truth,
                                 noisy(truth, 0.6, 1000 + 10 * k + seed), arm="logit_mix", k=k, seed=seed)
            paths = ablation_statistics(root / "full", {"fixed_alpha": root / "fixed",
                                                        "single_prompt": root / "absent"},
                                        datasets=["cifar10"], n_resamples=300, output_dir=root / "out")
            per_seed = read_csv(paths["per_seed"])
            summary = read_csv(paths["summary"])
            table = paths["table"].read_text(encoding="utf-8")
            config = json.loads(paths["config"].read_text(encoding="utf-8"))
        # 3 R20 ablations + fixed alpha, each 2 k x 3 seeds; single_prompt is skipped
        self.assertEqual(len(per_seed), 4 * 2 * 3)
        self.assertEqual({row["ablated_source"] for row in per_seed}, {"r20", "fixed_alpha"})
        self.assertTrue(all(float(row["mcnemar_p_holm"]) >= float(row["mcnemar_p"]) for row in per_seed))
        for component in ("text_initialization", "mixing_to_few_shot_only", "alpha_selection"):
            row = next(r for r in summary if r["component"] == component and r["k"] == "2")
            self.assertLess(float(row["mean_delta"]), -0.1)            # removing a helpful part hurts
            self.assertEqual(row["seeds_full_better"], "3")
            self.assertAlmostEqual(float(row["mean_delta"]),
                                   float(row["mean_ablated"]) - float(row["mean_full"]))
        self.assertIn("single_prompt", " ".join(config["notes"]))
        self.assertIn("| text_initialization | text_init_sgd | random_init_sgd (r20) | 1 |", table)
        self.assertIn("single_prompt", table)

    def test_ablation_control_has_identical_predictions(self):
        truth = labels(200, 12); ids = [f"cifar10:test:{i:05d}" for i in range(truth.size)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("full", "single"):
                test = root / name / "cifar10" / "test"; test.mkdir(parents=True)
                write_result(test, "linear_probe_k1_s0", ids, truth, noisy(truth, 0.6, 5),
                             arm="linear_probe", k=1, seed=0)
            paths = ablation_statistics(root / "full", {"single_prompt": root / "single"}, datasets=["cifar10"],
                                        n_resamples=100, output_dir=root / "out")
            (row,) = read_csv(paths["per_seed"])
        self.assertEqual(row["component"], "starting_prompt_control")
        self.assertEqual((float(row["delta"]), float(row["prediction_agreement"]), float(row["mcnemar_p"])),
                         (0.0, 1.0, 1.0))
        with self.assertRaises(ConfigurationError):
            ablation_statistics(root / "full", {"bogus": root})

    def test_missing_results_fail_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigurationError):
                fewshot_statistics(tmp)


if __name__ == "__main__":
    unittest.main()
