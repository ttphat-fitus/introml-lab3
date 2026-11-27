"""Clearly synthetic inputs for method correctness; no benchmark images or weights."""

import numpy as np

from clip_lab.fewshot.contracts import FeatureBundle, FeaturePartition, TextClassifier, content_hash
from clip_lab.fewshot.selection import load_protocol


def synthetic_bundle(classes=3, training_per_class=20, validation_per_class=4):
    rng = np.random.default_rng(719)
    text_weights = np.eye(512, dtype=np.float32)[:classes]
    names = tuple(f"synthetic_class_{index}" for index in range(classes))
    protocol = load_protocol()
    model = dict(protocol["model"])

    def partition(split, per_class):
        targets = np.repeat(np.arange(classes, dtype=np.int64), per_class)
        x = text_weights[targets] + rng.normal(0, 0.035, (len(targets), 512))
        x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
        ids = tuple(f"synthetic:{split}:{index:04d}" for index in range(len(targets)))
        return FeaturePartition(x, targets, ids, split)

    text = TextClassifier(text_weights, names, model,
                          {"strategy_id": "synthetic_only", "templates": ["a synthetic {}"],
                           "class_metadata": {}, "rendered_prompts": [[f"a synthetic {name}"] for name in names]})
    metadata = {"dataset": "synthetic", "version": "fixture-v1", "class_names": list(names),
                "model": model, "preprocessing_sha256": content_hash({"synthetic": "unit vectors"}),
                "feature_space": "projected_l2_512", "split_seed": 42, "validation_fraction": 0.1,
                "source_splits": {"train_pool": "synthetic_train", "validation": "synthetic_train", "test": "synthetic_test"},
                "data_kind": "synthetic"}
    return FeatureBundle(partition("train_pool", training_per_class), partition("validation", validation_per_class), text, metadata)


def synthetic_protocol():
    protocol = load_protocol()
    protocol["protocol_id"] = "synthetic-handoff-only"
    protocol["primary_metrics"]["synthetic"] = "top1_accuracy"
    protocol["linear_probe"]["c_values"] = [1.0]
    protocol["sgd"]["learning_rates"] = [0.1]
    protocol["sgd"]["lambdas"] = [0.01]
    # Keep all five seeds/k values, the 200-update budget, and mixture endpoints.
    protocol["mixing"]["alpha_values"] = [0, 0.5, 1]
    protocol["mixing"]["beta_values"] = [1]
    return protocol
