import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from clip_lab.publication import METHOD_ARMS, validate_population, checked_inputs, pet_diagnostic
from clip_lab.fewshot_reporting import _series_label, load_fewshot_records
from clip_lab.config import repository_root


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.protocols = {"fixture": {"primary_metrics": {"fixture": "top1_accuracy"},
                                       "k_values": [1], "seeds": [0, 1]}}
        self.rows = [{"dataset": "fixture", "method": method, "arm": arm,
                      "k": "0" if arm == "zero_shot" else "1", "seed": seed,
                      "top1_accuracy": .6, "macro_f1": .5}
                     for arm, method in METHOD_ARMS.items()
                     for seed in ([""] if arm == "zero_shot" else ["0", "1"])]

    def test_complete_population_and_single_zero_reference(self):
        validate_population(self.rows, self.protocols)
        extra = dict(self.rows[0], seed="0")
        with self.assertRaisesRegex(ValueError, "population"):
            validate_population(self.rows[1:] + [extra], self.protocols)

    def test_missing_duplicate_nonfinite_and_mislabeled_inputs_fail(self):
        for kind in ("missing", "duplicate", "nan", "method"):
            with self.subTest(kind=kind):
                rows = copy.deepcopy(self.rows)
                if kind == "missing": rows.pop()
                if kind == "duplicate": rows.append(dict(rows[-1]))
                if kind == "nan": rows[-1]["top1_accuracy"] = float("nan")
                if kind == "method": rows[-1]["method"] = "init"
                with self.assertRaises(ValueError):
                    validate_population(rows, self.protocols)

    def test_mixture_labels_identify_actual_components(self):
        label = _series_label(("mix", "logit_mix"), [("mix", "logit_mix")])
        self.assertIn("Zero-Shot", label)
        self.assertIn("Linear Probe", label)
        self.assertNotIn("Text-Init", label)

    def test_r22_does_not_silently_overwrite_duplicate_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fewshot-test.csv"
            path.write_text("dataset,method,arm,k,seed,top1_accuracy\nfixture,init,text_init_sgd,1,0,0.7\nfixture,init,text_init_sgd,1,0,0.8\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_fewshot_records(Path(tmp))

    def test_frozen_evidence_and_pet_selection_roundtrip(self):
        root = repository_root()
        if not (root / "outputs/metrics/fewshot/fewshot-test.csv").exists():
            self.skipTest("saved research corpus unavailable")
        rows, _, _ = checked_inputs(root)
        self.assertEqual(len(rows), 303)
        pet = pet_diagnostic(root)
        self.assertEqual([r["learning_rate"] for r in pet], [.1, 1.])
        self.assertEqual([r["lambda"] for r in pet], [.01, 0.])
        self.assertAlmostEqual(pet[1]["pooled_validation_mpca"], .5546546546546547)

    def test_changed_frozen_identity_is_rejected(self):
        from unittest.mock import patch
        root = repository_root()
        if not (root / "outputs/metrics/fewshot/fewshot-test.csv").exists():
            self.skipTest("saved research corpus unavailable")
        original = Path.read_text
        def changed(path, *args, **kwargs):
            text = original(path, *args, **kwargs)
            if path.name == "linear_probe_k16_s0.json" and path.parent.parent.name == "cub200":
                value = json.loads(text)
                value["input_identities"]["text"] = "different"
                return json.dumps(value)
            return text
        with patch.object(Path, "read_text", changed), self.assertRaisesRegex(ValueError, "identity"):
            checked_inputs(root)
