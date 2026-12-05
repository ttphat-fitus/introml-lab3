import unittest

import numpy as np

from clip_lab.config import ConfigurationError, load_yaml
from clip_lab.fewshot.prompts import starting_text_classifier
from clip_lab.fewshot.selection import load_protocol


class FakeFrozenEncoder:
    def __init__(self, protocol):
        self.model_id = protocol['model']['id']
        self.revision = protocol['model']['revision']

    def encode_texts(self, texts):
        # Deterministic fixture encoder; no downloaded weights or benchmark claims.
        rows=np.zeros((len(texts),512),dtype=np.float32)
        rows[:,0]=1
        return rows


def without(protocol, path):
    value = protocol
    for key in path[:-1]:
        value = value[key]
    value.pop(path[-1])
    return protocol


class StartingPromptTests(unittest.TestCase):
    def test_existing_starting_prompts_render_and_pin_model(self):
        protocol=load_protocol();model=FakeFrozenEncoder(protocol)
        for dataset, strategy in [('cifar10','paper_release_cifar10'),('oxford_iiit_pet','task_aware_ensemble'),
                                  ('cub200','field_guide')]:
            classifier=starting_text_classifier(load_yaml(f'configs/eval/{dataset}.yaml'),model,protocol)
            classifier.validate()
            self.assertEqual(classifier.prompt['strategy_id'],strategy)
            self.assertEqual(classifier.model,protocol['model'])
            if dataset=='oxford_iiit_pet':
                self.assertTrue(any('cat' in sentence for sentences in classifier.prompt['rendered_prompts'] for sentence in sentences))
                self.assertTrue(classifier.prompt['class_metadata'])

    def test_missing_cub_prompt_and_wrong_model_fail(self):
        protocol=load_protocol();model=FakeFrozenEncoder(protocol)
        protocol['starting_prompts']['cub200']['strategy_id']=None
        with self.assertRaisesRegex(ConfigurationError,'R12'):
            starting_text_classifier({'dataset':'cub200'},model,protocol)
        protocol=load_protocol()
        model.revision='a'*40
        with self.assertRaisesRegex(ConfigurationError,'differs'):
            starting_text_classifier(load_yaml('configs/eval/cifar10.yaml'),model,protocol)

    def test_inline_single_prompt_protocol(self):
        protocol=load_protocol('configs/fewshot/ablation-single-prompt.yaml');model=FakeFrozenEncoder(protocol)
        for dataset in ('cifar10','oxford_iiit_pet','cub200'):
            config=load_yaml(f'configs/eval/{dataset}.yaml')
            classifier=starting_text_classifier(config,model,protocol)
            classifier.validate()
            self.assertEqual(classifier.prompt['strategy_id'],'single_a_photo_of')
            self.assertEqual(classifier.prompt['templates'],['a photo of a {}.'])
            self.assertEqual(classifier.prompt['class_metadata'],{})
            rendered=classifier.prompt['rendered_prompts']
            self.assertEqual(len(rendered),len(config['class_names']))
            self.assertTrue(all(len(sentences)==1 for sentences in rendered))
            self.assertEqual(rendered[0],[f"a photo of a {config['class_names'][0]}."])

    def test_inline_prompt_rejects_empty_templates(self):
        protocol=load_protocol('configs/fewshot/ablation-single-prompt.yaml');model=FakeFrozenEncoder(protocol)
        protocol['starting_prompts']['cifar10']['templates']=[]
        with self.assertRaisesRegex(ConfigurationError,'template'):
            starting_text_classifier(load_yaml('configs/eval/cifar10.yaml'),model,protocol)

    def test_ablation_protocols_change_only_the_intended_key(self):
        variants={'configs/fewshot/ablation-single-prompt.yaml':('starting_prompts',),
                  'configs/fewshot/ablation-fixed-alpha.yaml':('mixing','alpha_values')}
        for path,changed in variants.items():
            variant,base=load_protocol(path),load_protocol()
            self.assertNotEqual(variant['protocol_id'],base['protocol_id'])
            variant.pop('protocol_id');base.pop('protocol_id')
            self.assertNotEqual(variant,base)
            self.assertEqual(without(variant,changed),without(base,changed))
        self.assertEqual(load_protocol('configs/fewshot/ablation-fixed-alpha.yaml')['mixing']['alpha_values'],[0.5])
