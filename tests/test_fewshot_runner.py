import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from clip_lab.cli import main
from clip_lab.config import ConfigurationError, repository_root
from clip_lab.fewshot.runner import (CSV_COLUMNS, Cell, _hyperparameters, build_grid, check_test_partition,
                                     is_done, load_experiment, run_fewshot)
from clip_lab.fewshot.contracts import content_hash
from clip_lab.fewshot.selection import run_validation
from fewshot_fixtures import synthetic_bundle, synthetic_protocol

CONFIG = repository_root() / "configs" / "experiments" / "fewshot.yaml"


_FIXTURE_DIR = tempfile.TemporaryDirectory()
SYNTHETIC_EVAL_CONFIG = Path(_FIXTURE_DIR.name) / "synthetic.yaml"
SYNTHETIC_EVAL_CONFIG.write_text("dataset: synthetic\n", encoding="utf-8")


def synthetic_experiment():
    exp = load_experiment(CONFIG)
    protocol = synthetic_protocol()
    protocol["starting_prompts"]["synthetic"] = {"strategy_id": "synthetic_only"}
    exp.update(protocol=protocol, protocol_sha256=content_hash(protocol),
               datasets={"synthetic": str(SYNTHETIC_EVAL_CONFIG)}, hyperparameters=_hyperparameters(protocol))
    return exp


def synthetic_hooks(bundle, test_metadata=None, events=None):
    """Offline stand-ins for the CLIP model, R13 cache and official test split."""
    events = events if events is not None else []
    rng = np.random.default_rng(5)
    targets = np.repeat(np.arange(3, dtype=np.int64), 6)
    x = bundle.text.weights[targets] + rng.normal(0, 0.05, (len(targets), 512))
    features = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    ids = [f"synthetic:test:{i:04d}" for i in range(len(targets))]
    metadata = {"context": {"dataset": "synthetic", "version": "fixture-v1",
                            "class_names": list(bundle.text.class_names), "model": bundle.metadata["model"],
                            "feature_space": "projected_l2_512", "split": "test", "source_split": "test"},
                "preprocessing_sha256": bundle.metadata["preprocessing_sha256"]}
    if test_metadata:
        metadata["context"].update(test_metadata)

    def prepare(config, protocol, **kwargs):
        events.append("prepare")
        return bundle

    def select(b, protocol, directory):
        events.append("select")
        return run_validation(b, protocol, directory)["freeze"]

    def features_hook(config, split, **kwargs):
        events.append(f"features:{split}")
        return SimpleNamespace(features=features, targets=targets, item_ids=ids, metadata=metadata)

    return SimpleNamespace(model=lambda config: None, prepare=prepare, features=features_hook, select=select), events


class ExperimentConfigTests(unittest.TestCase):
    def write_variant(self, directory, mutate):
        value = yaml.safe_load(CONFIG.read_text())
        mutate(value)
        path = Path(directory) / "fewshot.yaml"
        path.write_text(yaml.safe_dump(value))
        return path

    def test_default_config_parses_and_mirrors_protocol(self):
        exp = load_experiment(CONFIG)
        self.assertEqual(exp["k"], [0, 1, 2, 4, 8, 16])
        self.assertEqual(exp["hyperparameters"], _hyperparameters(exp["protocol"]))
        self.assertEqual(exp["hyperparameters"]["initialization"]["steps"], 200)

    def test_divergence_from_protocol_is_rejected(self):
        mutations = [lambda v: v["hyperparameters"]["linear_probe"]["c_values"].append(5),
                     lambda v: v["hyperparameters"]["initialization"].update(steps=100),
                     lambda v: v["hyperparameters"]["initialization"].update(early_stopping={"patience": 3}),
                     lambda v: v["hyperparameters"]["logit_mix"]["beta_values"].pop(),
                     lambda v: v.update(k=[0, 1, 2, 4, 8]),
                     lambda v: v.update(seeds=[0, 1, 2]),
                     lambda v: v.update(methods=["baseline", "bogus"])]
        for mutate in mutations:
            with tempfile.TemporaryDirectory() as directory:
                path = self.write_variant(directory, mutate)
                with self.assertRaises(ConfigurationError):
                    load_experiment(path)


class GridTests(unittest.TestCase):
    def setUp(self):
        self.exp = load_experiment(CONFIG)

    def test_full_grid_counts(self):
        grid = build_grid(self.exp)
        self.assertEqual((grid["cell_count"], grid["row_count"]), (228, 303))

    def test_ablation_configs_parse_and_count(self):
        root = repository_root() / "configs" / "experiments"
        expected = {"ablation-single-prompt.yaml": ("outputs/metrics/ablation/single_prompt", (228, 303)),
                    "ablation-fixed-alpha.yaml": ("outputs/metrics/ablation/fixed_alpha", (75, 75))}
        for name, (output_dir, counts) in expected.items():
            exp = load_experiment(root / name)
            self.assertEqual(exp["output_dir"], output_dir)
            self.assertEqual(exp["hyperparameters"], _hyperparameters(exp["protocol"]))
            self.assertNotEqual(exp["protocol_sha256"], self.exp["protocol_sha256"])
            grid = build_grid(exp)
            self.assertEqual((grid["cell_count"], grid["row_count"]), counts)
        fixed = load_experiment(root / "ablation-fixed-alpha.yaml")
        self.assertEqual(fixed["hyperparameters"]["logit_mix"]["alpha_values"], [0.5])
        self.assertEqual({cell.method for cell in build_grid(fixed)["cells"]}, {"mix"})

    def test_filtered_counts(self):
        grid = build_grid(self.exp, ["cifar10"], [1], [0])
        self.assertEqual((grid["cell_count"], grid["row_count"]), (3, 4))
        grid = build_grid(self.exp, ["cifar10"], [1, 2], [0, 1], ["init"])
        self.assertEqual((grid["cell_count"], grid["row_count"]), (4, 8))

    def test_k0_is_one_zero_shot_cell_per_dataset(self):
        grid = build_grid(self.exp, None, [0], [3], ["mix"])
        self.assertEqual([(c.dataset, c.method, c.k, c.seed) for c in grid["cells"]],
                         [(name, "zero_shot", 0, None) for name in self.exp["datasets"]])
        self.assertEqual(grid["row_count"], 3)
        without_zero = build_grid(self.exp, ["cifar10"], [1], [0], ["mix"])
        self.assertEqual([c.method for c in without_zero["cells"]], ["mix"])

    def test_overrides_must_be_subsets_of_config(self):
        for kwargs in ({"datasets": ["mnist"]}, {"k": [3]}, {"seeds": [9]}, {"methods": ["zero_shot"]},
                       {"k": [1, 1]}, {"seeds": []}):
            with self.assertRaises(ConfigurationError, msg=str(kwargs)):
                build_grid(self.exp, **kwargs)

    def test_cli_dry_run_and_error_exit(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["fewshot", "--dry-run", "--datasets", "cifar10", "--k", "1", "--seeds", "0"]), 0)
        text = out.getvalue()
        self.assertIn("cells: 3   result rows: 4", text)
        self.assertIn("init emits 2 result rows per cell", text)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["fewshot", "--dry-run", "--k", "3"]), 2)
        self.assertIn("clip-eval: error", err.getvalue())


class RunnerEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = synthetic_bundle()

    def run_cells(self, out, hooks, **kwargs):
        options = {"k": [0, 1], "seeds": [0], "output_dir": out, "hooks": hooks,
                   "experiment": synthetic_experiment(), "argv": ["fewshot", "--test"]}
        options.update(kwargs)
        return run_fewshot(**options)

    def test_test_evaluation_outputs_skip_and_force(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            hooks, events = synthetic_hooks(self.bundle)
            info_path = self.run_cells(out, hooks)
            # Validation selection and bundle strictly precede any access to test features.
            self.assertEqual(events, ["prepare", "select", "features:test"])
            info = json.loads(info_path.read_text())
            self.assertEqual(len(info["ran_cells"]), 4)
            self.assertEqual(info["skipped_cells"], [])
            for key in ("argv", "git", "model", "protocol_sha256", "started_at_utc", "finished_at_utc",
                        "effective_grid", "freeze_sha256", "environment"):
                self.assertIn(key, info)
            self.assertIn("dirty", info["git"])
            test_dir = out / "synthetic" / "test"
            names = sorted(p.name for p in test_dir.iterdir())
            expected = {"zero_shot_k0", "linear_probe_k1_s0", "text_init_sgd_k1_s0", "random_init_sgd_k1_s0",
                        "logit_mix_k1_s0"}
            self.assertEqual(names, sorted(f"{s}{e}" for s in expected for e in (".json", ".predictions.jsonl")))
            self.assertTrue((out / "synthetic" / "selection" / "freeze.json").is_file())
            record = json.loads((test_dir / "text_init_sgd_k1_s0.json").read_text())
            self.assertEqual((record["split"], record["method"], record["arm"]), ("test", "init", "text_init_sgd"))
            self.assertEqual(record["freeze_sha256"], info["freeze_sha256"]["synthetic"])

            with (out / "fewshot-test.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), CSV_COLUMNS)
                self.assertEqual(list(CSV_COLUMNS[:8]), ["dataset", "method", "arm", "k", "seed", "top1_accuracy",
                                                         "mean_per_class_accuracy", "macro_f1"])
                rows = list(reader)
            self.assertEqual(len(rows), 5)
            init_rows = [r for r in rows if r["method"] == "init"]
            self.assertEqual(sorted(r["arm"] for r in init_rows), ["random_init_sgd", "text_init_sgd"])
            self.assertEqual({(r["method"], r["arm"]) for r in rows},
                             {("zero_shot", "zero_shot"), ("baseline", "linear_probe"), ("init", "text_init_sgd"),
                              ("init", "random_init_sgd"), ("mix", "logit_mix")})
            self.assertEqual([r["seed"] for r in rows if r["method"] == "zero_shot"], [""])
            for row in rows:
                self.assertTrue(0.0 <= float(row["top1_accuracy"]) <= 1.0)

            # Second run skips everything and does not touch model/features/selection again.
            hooks2, events2 = synthetic_hooks(self.bundle)
            info2 = json.loads(self.run_cells(out, hooks2).read_text())
            self.assertEqual(events2, [])
            self.assertEqual((len(info2["ran_cells"]), len(info2["skipped_cells"])), (0, 4))

            # --force reruns the cells but reuses the stored freeze (no new selection).
            hooks3, events3 = synthetic_hooks(self.bundle)
            info3 = json.loads(self.run_cells(out, hooks3, force=True).read_text())
            self.assertEqual(events3, ["prepare", "features:test"])
            self.assertEqual(len(info3["ran_cells"]), 4)

            # A cell produced under a different freeze must not be silently mixed in.
            path = test_dir / "logit_mix_k1_s0.json"
            tampered = json.loads(path.read_text())
            tampered["freeze_sha256"] = "0" * 64
            path.write_text(json.dumps(tampered))
            with self.assertRaises(ConfigurationError):
                self.run_cells(out, synthetic_hooks(self.bundle)[0])

    def test_stale_or_edited_freeze_is_rejected_even_when_all_cells_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.run_cells(out, synthetic_hooks(self.bundle)[0], k=[0])
            # Protocol changed after selection: the stored freeze no longer applies.
            changed = synthetic_experiment()
            changed["protocol_sha256"] = "1" * 64
            with self.assertRaisesRegex(ConfigurationError, "different protocol"):
                self.run_cells(out, synthetic_hooks(self.bundle)[0], k=[0], experiment=changed)
            # Hand-edited freeze.json fails its own digest.
            path = out / "synthetic" / "selection" / "freeze.json"
            freeze = json.loads(path.read_text())
            freeze["selected"]["1"]["linear_probe"]["C"] = 123.0
            path.write_text(json.dumps(freeze))
            with self.assertRaisesRegex(ConfigurationError, "digest mismatch"):
                self.run_cells(out, synthetic_hooks(self.bundle)[0], k=[0])

    def test_partial_skip_runs_only_pending_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.run_cells(out, synthetic_hooks(self.bundle)[0], k=[1], methods=["baseline"])
            exp_cells = [Cell("synthetic", "baseline", 1, 0), Cell("synthetic", "mix", 1, 0)]
            self.assertEqual([is_done(out, cell) for cell in exp_cells], [True, False])
            info = json.loads(self.run_cells(out, synthetic_hooks(self.bundle)[0], k=[1], methods=["baseline", "mix"]).read_text())
            self.assertEqual([c["method"] for c in info["ran_cells"]], ["mix"])
            self.assertEqual([c["method"] for c in info["skipped_cells"]], ["baseline"])

    def test_test_provenance_mismatch_is_rejected_before_any_cell(self):
        for override in ({"source_split": "train"}, {"dataset": "other"}, {"version": "v2"}):
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                hooks, _ = synthetic_hooks(self.bundle, test_metadata=override)
                with self.assertRaises(ConfigurationError):
                    self.run_cells(out, hooks)
                self.assertFalse((out / "synthetic" / "test").exists())

    def test_overlapping_test_ids_are_rejected(self):
        hooks, _ = synthetic_hooks(self.bundle)
        test = hooks.features({}, "test")
        test.item_ids[0] = self.bundle.validation.sample_ids[0]
        with self.assertRaises(ConfigurationError):
            check_test_partition(test, self.bundle)


if __name__ == "__main__":
    unittest.main()
