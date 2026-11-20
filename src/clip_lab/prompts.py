"""Prompt-set loading and class embedding construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ConfigurationError, load_yaml
from .model import ClipModel, normalize_rows
from .datasets import normalize_label


@dataclass(frozen=True)
class PromptSet:
    strategy_id: str
    templates: tuple[str, ...]
    source: str
    aggregation: str = "mean_normalized_text_embeddings"


def load_baseline(config: dict[str, Any], classes: list[str]) -> PromptSet:
    prompt_config = load_yaml(config["prompt_baseline"])
    if [normalize_label(name) for name in prompt_config.get("classes", [])] != [
        normalize_label(name) for name in classes
    ]:
        raise ConfigurationError("Paper-release prompt class order does not match the evaluation class order")
    templates = tuple(str(value) for value in prompt_config.get("templates", []))
    if not templates:
        raise ConfigurationError(f"No paper-release templates configured in {config['prompt_baseline']}")
    return PromptSet(
        strategy_id=f"paper_release_{config['dataset']}",
        templates=templates,
        source=f"{prompt_config.get('source_repository')}@{prompt_config.get('source_revision')}/{prompt_config.get('source_path')}",
        aggregation=str(prompt_config.get("aggregation", "mean_normalized_text_embeddings")),
    )


def load_candidates(config: dict[str, Any], classes: list[str]) -> tuple[list[PromptSet], dict[str, Any]]:
    experiment_config = load_yaml("configs/experiments/prompt-strategies.yaml")
    entries = experiment_config.get("strategies", {}).get(config["dataset"], [])
    if not entries:
        raise ConfigurationError(f"No prompt strategies configured for {config['dataset']}")
    metadata = experiment_config.get("class_metadata", {}).get(config["dataset"], {})
    if metadata and {normalize_label(key) for key in metadata} != {normalize_label(name) for name in classes}:
        raise ConfigurationError(f"Class metadata does not cover exactly the classes in {config['dataset']}")
    candidates: list[PromptSet] = []
    for entry in entries:
        templates = tuple(str(value) for value in entry.get("templates", []))
        if not templates:
            raise ConfigurationError(f"Prompt strategy '{entry.get('id')}' has no templates")
        candidates.append(
            PromptSet(
                strategy_id=str(entry["id"]),
                templates=templates,
                source="configs/experiments/prompt-strategies.yaml",
                aggregation=str(entry.get("aggregation", "mean_normalized_text_embeddings")),
            )
        )
    return candidates, metadata


def _format_template(template: str, class_name: str, class_metadata: dict[str, Any]) -> str:
    if "{class_name}" in template:
        return template.format(class_name=class_name, **class_metadata)
    return template.format(class_name)


def render_prompts(
    class_names: list[str],
    prompt_set: PromptSet,
    *,
    class_metadata: dict[str, Any] | None = None,
) -> list[list[str]]:
    normalized_metadata = {
        normalize_label(name): values for name, values in (class_metadata or {}).items()
    }
    rendered: list[list[str]] = []
    for class_name in class_names:
        details = normalized_metadata.get(normalize_label(class_name), {})
        # The preregistered Oxford map stores each class's species as a scalar.
        # Expose that value under the named placeholder used in the templates.
        if isinstance(details, str):
            details = {"species": details}
        rendered.append([_format_template(template, class_name, details) for template in prompt_set.templates])
    return rendered


def build_class_embeddings(
    model: ClipModel,
    class_names: list[str],
    prompt_set: PromptSet,
    *,
    class_metadata: dict[str, Any] | None = None,
) -> np.ndarray:
    rendered = render_prompts(class_names, prompt_set, class_metadata=class_metadata)
    flat_prompts = [prompt for class_prompts in rendered for prompt in class_prompts]
    prompt_embeddings = model.encode_texts(flat_prompts)
    prompt_embeddings = prompt_embeddings.reshape(len(class_names), len(prompt_set.templates), -1)
    return normalize_rows(prompt_embeddings.mean(axis=1))
