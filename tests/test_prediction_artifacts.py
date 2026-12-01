import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from clip_lab.config import ConfigurationError
from clip_lab.evaluate import (_make_result, _metric_result, _persist_predictions, _write_result,
                               run_final_comparison, select_prompt_strategy)
from clip_lab.predictions import PairedDataUnavailable, pair_predictions, read_predictions, write_predictions
from clip_lab.prompts import PromptSet
from clip_lab.reporting import create_report_artifacts


class PredictionTests(unittest.TestCase):
    def test_paired_alignment_and_rejections(self):
        with tempfile.TemporaryDirectory() as root:
            a = {'prediction_artifact': write_predictions(Path(root)/'a.jsonl', ['b','a'], [0,1], [1,1], ['cat','dog'])}
            b = {'prediction_artifact': write_predictions(Path(root)/'b.jsonl', ['a','b'], [1,0], [0,0], ['cat','dog'])}
            paired = pair_predictions(a,b,root,root)
            self.assertEqual(paired['sample_ids'], ['a','b'])
            np.testing.assert_array_equal(paired['left_predictions'], [1,1])
            np.testing.assert_array_equal(paired['right_predictions'], [0,0])
            changed = {'prediction_artifact': write_predictions(Path(root)/'c.jsonl', ['a','b'], [0,0], [0,0], ['cat','dog'])}
            with self.assertRaisesRegex(ConfigurationError,'ground-truth'): pair_predictions(a,changed,root,root)
            changed = {'prediction_artifact': write_predictions(Path(root)/'d.jsonl', ['a','c'], [1,0], [0,0], ['cat','dog'])}
            with self.assertRaisesRegex(ConfigurationError,'populations'): pair_predictions(a,changed,root,root)
            (Path(root)/'a.jsonl').write_text('tampered')
            with self.assertRaisesRegex(ConfigurationError,'digest'): read_predictions(a,root)

    def test_bad_labels_duplicate_ids_and_metrics_mismatch_fail(self):
        with tempfile.TemporaryDirectory() as root:
            for ids, truth, predicted in [(['a','a'],[0,1],[0,1]), (['a','b'],[0,3],[0,1]),
                                           (['a','b'],[0,1],[0.2,1.0])]:
                with self.assertRaises(ConfigurationError):
                    write_predictions(Path(root)/'x.jsonl', ids, truth, predicted, ['cat','dog'])
            with self.assertRaisesRegex(ConfigurationError,'reproduce'):
                write_predictions(Path(root)/'x.jsonl',['a','b'],[0,1],[0,1],['cat','dog'],
                                   expected_metrics={'top1_accuracy':0.5})

    def test_existing_aggregate_reports_remain_readable(self):
        paths = sorted(path for path in Path('outputs/metrics').glob('*/final_test_*.json')
                       if 'prediction_artifact' not in json.loads(path.read_text())['baseline'])
        self.assertEqual(len(paths), 3)   # historical cifar10, oxford_iiit_pet, cub200 (before R19 reruns)
        with tempfile.TemporaryDirectory() as root:
            csv_path, fig = create_report_artifacts(paths, root)
            self.assertTrue(fig.is_file())
            self.assertIn('historical aggregate-only result', csv_path.read_text())
            historical = json.loads(paths[0].read_text())
            with self.assertRaises(PairedDataUnavailable): read_predictions(historical['baseline'], paths[0].parent)

    def test_new_zero_shot_path_writes_predictions_without_changing_scores(self):
        bundle = SimpleNamespace(name='synthetic', class_names=['cat','dog'], targets=np.array([0,1]),
                                 item_ids=['a','b'], version='fixture', source='fixture', usage_terms='synthetic',
                                 split_indices=[0,1], split_digest='fixture')
        model = SimpleNamespace(metadata=lambda:{'id':'fixture','revision':'a'*40},device='cpu')
        config = {'model':model.metadata(),'train_split':'train','test_split':'test','seed':42}
        prompt = PromptSet('fixture',('a {}',),'fixture')
        with patch('clip_lab.evaluate.build_class_embeddings',return_value=np.eye(2)):
            metrics = _metric_result(np.eye(2),bundle,model,prompt,{})
        self.assertEqual(metrics['top1_accuracy'],1.0)
        self.assertEqual(metrics['predictions'],[0,1])
        result = _make_result(config=config,bundle=bundle,model=model,prompt_set=prompt,
                              metrics=copy.deepcopy(metrics),elapsed_seconds=0,split='validation')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'result.json'
            _persist_predictions(result,bundle,path,'baseline');_write_result(result,path)
            data=json.loads(path.read_text())
            self.assertEqual(data['schema_version'],2)
            self.assertNotIn('predictions',data['metrics'])
            rows,_=read_predictions(data,root)
            self.assertEqual([row['y_pred'] for row in rows],metrics['predictions'])

    def test_selection_and_final_export_all_prediction_sidecars(self):
        bundle = SimpleNamespace(name='synthetic', class_names=['cat','dog'], targets=np.array([0,1]),
                                 item_ids=['a','b'], version='fixture', source='fixture', usage_terms='synthetic',
                                 split_indices=[0,1], split_digest='fixture')
        model = SimpleNamespace(metadata=lambda:{'id':'fixture','revision':'a'*40},device='cpu')
        config = {'dataset':'synthetic','model':model.metadata(),'class_names':bundle.class_names,
                  'train_split':'train','test_split':'test','seed':42}
        baseline = PromptSet('paper_release_fixture',('a {}',),'fixture')
        candidates = [PromptSet('candidate_a',('a {}',),'fixture'), PromptSet('candidate_b',('a {}',),'fixture')]
        with tempfile.TemporaryDirectory() as root:
            with (patch('clip_lab.evaluate._output_dir',return_value=Path(root)),
                  patch('clip_lab.evaluate._load_run_context',return_value=(config,bundle,model,np.eye(2))),
                  patch('clip_lab.evaluate.load_baseline',return_value=baseline),
                  patch('clip_lab.evaluate.load_candidates',return_value=(candidates,{})),
                  patch('clip_lab.evaluate.build_class_embeddings',return_value=np.eye(2))):
                selection_path = select_prompt_strategy('unused')
                selection = json.loads(selection_path.read_text())
                for run in [selection['baseline'],*selection['candidate_results'],selection['selected_strategy']]:
                    records,_ = read_predictions(run,root)
                    self.assertEqual(len(records),2)
                with (patch('clip_lab.evaluate.load_yaml',return_value=config),
                      patch('clip_lab.evaluate.load_benchmark',return_value=bundle),
                      patch('clip_lab.evaluate.ClipModel',return_value=model),
                      patch('clip_lab.evaluate._encode_images',return_value=np.eye(2))):
                    final_path = run_final_comparison('unused',selection_path)
                final=json.loads(final_path.read_text())
                self.assertEqual(final['schema_version'],2)
                paired=pair_predictions(final['baseline'],final['selected'],root,root)
                np.testing.assert_array_equal(paired['left_predictions'],paired['right_predictions'])
                self.assertEqual(final['delta_selected_minus_baseline']['top1_accuracy'],0.0)
