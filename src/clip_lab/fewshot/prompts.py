"""Build the declared zero-shot starting classifier for the R13 cache producer."""

from typing import Any

from ..config import ConfigurationError
from ..prompts import build_class_embeddings, load_baseline, load_candidates, render_prompts
from .contracts import TextClassifier


def starting_text_classifier(dataset_config: dict[str, Any], model: Any,
                             protocol: dict[str, Any]) -> TextClassifier:
    dataset = dataset_config["dataset"]
    starting = protocol["starting_prompts"].get(dataset, {})
    strategy = starting.get("strategy_id")
    if not strategy:
        raise ConfigurationError(f"{dataset} requires a versioned starting prompt from R12")
    if {"id": model.model_id, "revision": model.revision} != protocol["model"]:
        raise ConfigurationError("Starting text model differs from the protocol")
    classes = dataset_config["class_names"]
    baseline = load_baseline(dataset_config, classes)
    if strategy == baseline.strategy_id:
        prompt, metadata = baseline, {}
    else:
        candidates, metadata = load_candidates(dataset_config, classes)
        matches = [item for item in candidates if item.strategy_id == strategy]
        if len(matches) != 1:
            raise ConfigurationError(f"Starting strategy {strategy!r} is absent from the candidate bank")
        prompt = matches[0]
    payload = {"strategy_id": prompt.strategy_id, "templates": list(prompt.templates),
               "aggregation": prompt.aggregation, "source": prompt.source, "class_metadata": metadata,
               "rendered_prompts": render_prompts(classes, prompt, class_metadata=metadata)}
    return TextClassifier(build_class_embeddings(model, classes, prompt, class_metadata=metadata),
                          tuple(classes), dict(protocol["model"]), payload)
