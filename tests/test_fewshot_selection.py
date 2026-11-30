import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from clip_lab.config import ConfigurationError
from clip_lab.fewshot.artifacts import freeze_manifest, validate_frozen
from clip_lab.fewshot.classifiers import FitError
from clip_lab.fewshot.contracts import content_hash
from clip_lab.fewshot.sampling import sample_k_shot
from clip_lab.fewshot.selection import choose_candidate, run_validation, validate_protocol
from clip_lab.predictions import pair_predictions
from fewshot_fixtures import synthetic_bundle, synthetic_protocol


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.bundle = synthetic_bundle()
        self.protocol = synthetic_protocol()

    def candidate(self, score, seeds=range(5), method='linear_probe'):
        return {"settings": {"C": score}, "rows": [
            {"split": "validation", "seed": seed, "method": method,
             "metrics": {"top1_accuracy": score, "macro_f1": score, "mean_per_class_accuracy": score}}
            for seed in seeds], "errors": []}

    def frozen(self):
        samples = [sample_k_shot(self.bundle.train_pool, self.bundle.text.class_names, k, seed).as_dict()
                   for k in self.protocol['k_values'] for seed in self.protocol['seeds']]
        settings = {str(k): {"linear_probe": {"C": 1.0},
                            "initialization": {"learning_rate": 0.1, "lambda": 0.01, "steps": 200},
                            "logit_mix": {"alpha": 0, "beta": 1, "endpoint": "zero_shot"}}
                    for k in self.protocol['k_values']}
        return freeze_manifest(self.bundle, self.protocol, settings, samples)

    def test_all_seed_means_incomplete_failure_and_ties(self):
        a, b = self.candidate(0.7), self.candidate(0.9, range(4))
        c = self.candidate(0.7)
        self.assertEqual(choose_candidate([a, b, c], list(range(5)), 'top1_accuracy')['candidate_index'], 0)
        c['rows'][0]['metrics']['macro_f1'] = 0.8
        self.assertEqual(choose_candidate([a, b, c], list(range(5)), 'top1_accuracy')['candidate_index'], 2)
        a['errors'] = [{'seed': 4, 'error': 'failed'}]
        with self.assertRaises(FitError): choose_candidate([a, b], list(range(5)), 'top1_accuracy')

    def test_test_results_rejected_even_when_they_score_higher(self):
        a = self.candidate(1.0)
        a['rows'][0]['split'] = 'test'
        with self.assertRaisesRegex(ConfigurationError, 'non-validation'):
            choose_candidate([a], list(range(5)), 'top1_accuracy')

    def test_initialization_selects_all_seed_arm_pairs_together(self):
        a, b = self.candidate(0.9, method='random_init_sgd'), self.candidate(0.7, method='random_init_sgd')
        a['rows'] += self.candidate(0.1, method='text_init_sgd')['rows']
        b['rows'] += self.candidate(0.7, method='text_init_sgd')['rows']
        chosen = choose_candidate([a, b], list(range(5)), 'top1_accuracy', arms=('random_init_sgd', 'text_init_sgd'))
        self.assertEqual(chosen['candidate_index'], 1)
        self.assertAlmostEqual(chosen['metrics']['top1_accuracy'], 0.7)

    def test_freeze_rejects_changed_inputs_config_and_mutations(self):
        frozen = self.frozen()
        validate_frozen(frozen, self.bundle, self.protocol)
        bad = copy.deepcopy(frozen); bad['selected']['1']['linear_probe']['C'] = 7
        with self.assertRaisesRegex(ConfigurationError, 'digest'): validate_frozen(bad, self.bundle, self.protocol)
        bad['sha256'] = content_hash({k: v for k, v in bad.items() if k != 'sha256'})
        with self.assertRaisesRegex(ConfigurationError, 'grids'): validate_frozen(bad, self.bundle, self.protocol)
        changed = copy.deepcopy(self.protocol); changed['mixing']['beta_values'].append(1000)
        with self.assertRaises(ConfigurationError): validate_frozen(frozen, self.bundle, changed)
        for metadata_key, value in [('preprocessing_sha256', 'b'*64), ('split_seed', 43)]:
            metadata = copy.deepcopy(self.bundle.metadata); metadata[metadata_key] = value
            with self.assertRaises(ConfigurationError): validate_frozen(frozen, replace(self.bundle, metadata=metadata), self.protocol)
        prompt = copy.deepcopy(self.bundle.text.prompt)
        prompt['class_metadata'] = {'synthetic_class_0': {'species': 'changed'}}
        with self.assertRaises(ConfigurationError):
            validate_frozen(frozen, replace(self.bundle, text=replace(self.bundle.text, prompt=prompt)), self.protocol)
        prompt = copy.deepcopy(self.bundle.text.prompt); prompt['rendered_prompts'][0][0] += ' changed'
        with self.assertRaises(ConfigurationError):
            validate_frozen(frozen, replace(self.bundle, text=replace(self.bundle.text, prompt=prompt)), self.protocol)
        features = np.roll(self.bundle.train_pool.features, 1, axis=0)
        with self.assertRaises(ConfigurationError):
            validate_frozen(frozen, replace(self.bundle, train_pool=replace(self.bundle.train_pool, features=features)), self.protocol)
        metadata = copy.deepcopy(self.bundle.metadata)
        metadata['model']['revision'] = 'a'*40
        text = replace(self.bundle.text, model=metadata['model'])
        with self.assertRaises(ConfigurationError):
            validate_frozen(frozen, replace(self.bundle, text=text, metadata=metadata), self.protocol)
        names = tuple(reversed(self.bundle.text.class_names))
        metadata = copy.deepcopy(self.bundle.metadata); metadata['class_names'] = list(names)
        text = replace(self.bundle.text, class_names=names)
        with self.assertRaises(ConfigurationError):
            validate_frozen(frozen, replace(self.bundle, text=text, metadata=metadata), self.protocol)

    def test_cub_requires_explicit_r12_prompt(self):
        metadata = copy.deepcopy(self.bundle.metadata); metadata.update(dataset='cub200', data_kind='benchmark')
        bundle = replace(self.bundle, metadata=metadata)
        protocol = copy.deepcopy(self.protocol); protocol['starting_prompts']['cub200']['strategy_id'] = None
        with self.assertRaisesRegex(ConfigurationError, 'R12'): validate_protocol(protocol, bundle)
        # The versioned R12 prompt must also match the bundle's text classifier.
        with self.assertRaisesRegex(ConfigurationError, 'starting prompt differs'):
            validate_protocol(self.protocol, bundle)

    def test_full_fixture_handoff_preserves_all_methods_and_freeze(self):
        old_threads = torch.get_num_threads(); torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as root:
                result = run_validation(self.bundle, self.protocol, root)
                validate_frozen(result['freeze'], self.bundle, self.protocol)
                self.assertEqual(set(result['by_k']), {'1', '2', '4', '8', '16'})
                self.assertEqual(result['data_kind'], 'synthetic')
                self.assertEqual(len(result['freeze']['samples']), 25)
                for group in result['by_k'].values():
                    self.assertEqual(group['selected']['logit_mix']['endpoint'], 'zero_shot')
                    rows = group['candidates']['initialization'][0]['rows']
                    self.assertEqual(len(rows), 10)
                    self.assertEqual({row['method'] for row in rows}, {'random_init_sgd', 'text_init_sgd'})
                import json
                zero_path = Path(root) / (result['zero_shot']['run_id'] + '.json')
                candidate = result['by_k']['1']['candidates']['linear_probe'][0]['rows'][0]
                head_path = Path(root) / (candidate['run_id'] + '.json')
                paired = pair_predictions(json.loads(zero_path.read_text()), json.loads(head_path.read_text()), root, root)
                self.assertEqual(len(paired['sample_ids']), len(self.bundle.validation.sample_ids))
                with self.assertRaisesRegex(ConfigurationError, 'must be empty'):
                    run_validation(self.bundle, self.protocol, root)
        finally:
            torch.set_num_threads(old_threads)
