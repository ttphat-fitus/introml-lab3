"""R05: reproduce zero-shot CLIP ViT-B/32 with the official openai/CLIP package.

The project pipeline (`clip-eval`) uses the Sentence Transformers checkpoint and the
Hugging Face CLIP image processor. This module evaluates the same official split,
class names and paper-release prompts with OpenAI's released ViT-B/32 weights and
preprocessing, then crosses the two factors (weights x image preprocessing) so the
gap to the paper (arXiv Table 11) can be attributed instead of guessed.

openai/CLIP is intentionally not in uv.lock (it is only needed for this check):

    uv run --locked --with "clip @ git+https://github.com/openai/CLIP@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6" \
        python -m clip_lab.openai_reproduction --config configs/eval/cifar10.yaml

Nothing here selects a prompt, model or setting; every arm is fixed in advance, so
evaluating on the already-observed official test split does not feed back into any
choice. Use --limit for a smoke run (written under outputs/runs/, not outputs/metrics/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .config import ConfigurationError, load_yaml, repository_root
from .datasets import load_benchmark
from .metrics import classification_metrics
from .model import normalize_rows
from .predictions import write_predictions
from .prompts import PromptSet, load_baseline, render_prompts

OPENAI_CLIP_REPOSITORY = "https://github.com/openai/CLIP"
OPENAI_CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
OPENAI_MODEL_NAME = "ViT-B/32"
SINGLE_PROMPT = "a photo of a {}."
# (arm id, image/text weights, image preprocessing). The last arm is the project pipeline.
IMAGE_ARMS = (
    ("openai_official", "openai", "openai"),
    ("openai_weights_hf_preprocessing", "openai", "hf"),
    ("st_weights_openai_preprocessing", "st", "openai"),
    ("project_pipeline", "st", "hf"),
)
REFERENCE_ARM = "openai_official"
PROJECT_ARM = "project_pipeline"


def ensemble_class_weights(encode: Callable[[list[str]], np.ndarray], rendered: Sequence[Sequence[str]]) -> np.ndarray:
    """Average L2-normalized prompt embeddings per class, then renormalize (CLIP prompt ensembling)."""
    if not rendered or not rendered[0]:
        raise ConfigurationError("Prompt ensemble needs at least one class and one template")
    templates = len(rendered[0])
    if any(len(prompts) != templates for prompts in rendered):
        raise ConfigurationError("Every class must render the same number of prompts")
    flat = [prompt for prompts in rendered for prompt in prompts]
    embeddings = normalize_rows(np.asarray(encode(flat), dtype=np.float32))
    if embeddings.shape[0] != len(flat):
        raise ConfigurationError("Text encoder returned a different number of embeddings than prompts")
    return normalize_rows(embeddings.reshape(len(rendered), templates, -1).mean(axis=1))


def paired_comparison(targets: np.ndarray, reference: np.ndarray, other: np.ndarray) -> dict[str, Any]:
    """Descriptive paired counts plus an exact two-sided McNemar test (binomial on discordant pairs)."""
    from scipy.stats import binomtest

    targets, reference, other = (np.asarray(value) for value in (targets, reference, other))
    if not (targets.shape == reference.shape == other.shape) or targets.ndim != 1:
        raise ConfigurationError("Paired comparison needs aligned 1-D label arrays")
    reference_correct, other_correct = reference == targets, other == targets
    only_reference = int(np.sum(reference_correct & ~other_correct))
    only_other = int(np.sum(~reference_correct & other_correct))
    discordant = only_reference + only_other
    p_value = 1.0 if discordant == 0 else float(binomtest(only_reference, discordant, 0.5).pvalue)
    return {"n": int(targets.size), "prediction_agreement": float(np.mean(reference == other)),
            "only_reference_correct": only_reference, "only_other_correct": only_other,
            "accuracy_delta_other_minus_reference": (only_other - only_reference) / targets.size,
            "exact_mcnemar_p_two_sided": p_value}


class _RunningDifference:
    """Max/mean absolute difference between two pixel tensors, accumulated over batches."""

    def __init__(self) -> None:
        self.maximum, self.total, self.count = 0.0, 0.0, 0

    def update(self, left: np.ndarray, right: np.ndarray) -> None:
        difference = np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))
        self.maximum = max(self.maximum, float(difference.max()))
        self.total += float(difference.sum())
        self.count += difference.size

    def summary(self) -> dict[str, float]:
        return {"max_abs": self.maximum, "mean_abs": self.total / max(self.count, 1)}


def _load_openai(device: str) -> tuple[Any, Any, dict[str, Any]]:
    try:
        import clip
    except ImportError as exc:
        raise RuntimeError(
            "openai/CLIP is not installed. Run with: uv run --locked --with "
            f"\"clip @ git+{OPENAI_CLIP_REPOSITORY}@{OPENAI_CLIP_REVISION}\" python -m clip_lab.openai_reproduction ..."
        ) from exc
    url = clip.clip._MODELS[OPENAI_MODEL_NAME]
    model, preprocess = clip.load(OPENAI_MODEL_NAME, device=device, jit=False)
    model.eval()
    info = {"package": f"{OPENAI_CLIP_REPOSITORY}@{OPENAI_CLIP_REVISION}", "model": OPENAI_MODEL_NAME,
            "weights_url": url, "weights_sha256": url.split("/")[-2],
            "weights_sha256_note": "clip.load verifies the downloaded file against this SHA-256",
            "dtype": str(next(model.parameters()).dtype), "preprocessing": repr(preprocess)}
    return model, preprocess, info


def _hf_clip(st_model: Any) -> Any:
    module = st_model[0]
    for name in ("model", "auto_model"):
        candidate = getattr(module, name, None)
        if candidate is not None and hasattr(candidate, "get_image_features"):
            return candidate
    raise RuntimeError("Could not find the Hugging Face CLIP model inside the Sentence Transformers module")


def _image_features(output: Any) -> Any:
    # transformers may return a tensor or a model output whose pooler_output holds the projection.
    return output if hasattr(output, "shape") else output.pooler_output


def _environment(device: str) -> dict[str, Any]:
    import torch

    packages = {}
    for name in ("torch", "torchvision", "sentence-transformers", "transformers", "pillow", "numpy",
                 "scikit-learn", "scipy", "clip"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "device": device,
            "torch_threads": torch.get_num_threads(), "packages": packages}


def run_reproduction(config_path: str | Path, *, split: str = "test", batch_size: int = 64,
                     limit: int | None = None, output_dir: str | Path | None = None) -> Path:
    import torch

    from .model import ClipModel

    started = time.perf_counter()
    config = load_yaml(config_path)
    dataset = str(config["dataset"])
    bundle = load_benchmark(config, split, batch_size=batch_size)
    count = len(bundle.item_ids) if limit is None else min(limit, len(bundle.item_ids))
    if count < 1:
        raise ConfigurationError("--limit must be positive")

    st = ClipModel(config["model"]["id"], revision=config["model"]["revision"])
    device = st.device
    openai_model, openai_preprocess, openai_info = _load_openai(device)
    hf_model = _hf_clip(st.model)
    hf_processor = st.model[0].processor.image_processor

    paper_prompts = load_baseline(config, bundle.class_names)
    prompt_sets = {"paper_ensemble": paper_prompts,
                   "single_prompt": PromptSet("single_a_photo_of", (SINGLE_PROMPT,), "CLIP paper Section 3.1.4")}
    rendered = {key: render_prompts(bundle.class_names, value) for key, value in prompt_sets.items()}

    def openai_text(texts: list[str]) -> np.ndarray:
        import clip

        with torch.no_grad():
            tokens = clip.tokenize(texts).to(device)
            return openai_model.encode_text(tokens).float().cpu().numpy()

    text_weights = {(weights, key): ensemble_class_weights(encoder, rendered[key])
                    for weights, encoder in (("openai", openai_text), ("st", st.encode_texts))
                    for key in rendered}

    features: dict[tuple[str, str], list[np.ndarray]] = {(w, p): [] for _, w, p in IMAGE_ARMS}
    pixel_difference = _RunningDifference()
    project_check: dict[str, Any] = {}
    seen = 0
    for images, _targets, item_ids in bundle.loader:
        if seen >= count:
            break
        images = images[: count - seen]
        pixels = {"openai": torch.stack([openai_preprocess(image) for image in images]),
                  "hf": hf_processor(images=images, return_tensors="pt")["pixel_values"]}
        pixel_difference.update(pixels["openai"].numpy(), pixels["hf"].numpy())
        with torch.no_grad():
            for _, weights, preprocessing in IMAGE_ARMS:
                batch = pixels[preprocessing].to(device)
                if weights == "openai":
                    values = openai_model.encode_image(batch.to(next(openai_model.parameters()).dtype))
                else:
                    values = _image_features(hf_model.get_image_features(pixel_values=batch))
                features[(weights, preprocessing)].append(normalize_rows(values.float().cpu().numpy()))
        if not project_check:
            # Confirm the cross-factor path equals clip-eval's own encoder call on real images.
            reference = st.encode_images(images, batch_size=batch_size)
            difference = np.abs(reference - features[("st", "hf")][0])
            project_check = {"images_checked": len(images), "max_abs_embedding_difference": float(difference.max())}
            if difference.max() > 1e-4:
                raise RuntimeError(f"Cross-factor ST path differs from ClipModel.encode_images: {project_check}")
        seen += len(images)
        print(f"{dataset} {split}: encoded {seen}/{count}", file=sys.stderr, flush=True)

    targets = np.asarray(bundle.targets[:count])
    item_ids = list(bundle.item_ids[:count])
    image_features = {key: np.concatenate(value) for key, value in features.items()}

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if output_dir is not None:
        root = Path(output_dir)
    elif limit is not None:
        root = repository_root() / "outputs" / "runs" / "r05-smoke"
    else:
        root = repository_root() / "outputs" / "metrics" / dataset
    path = root / f"r05_openai_reproduction_{split}_{timestamp}.json"

    arms: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for arm, weights, preprocessing in IMAGE_ARMS:
        for key, prompt_set in prompt_sets.items():
            arm_id = arm if key == "paper_ensemble" else f"{arm}__single_prompt"
            scores = image_features[(weights, preprocessing)] @ text_weights[(weights, key)].T
            metrics = classification_metrics(targets, scores, bundle.class_names)
            predicted = np.asarray(metrics.pop("predictions"))
            predictions[arm_id] = predicted
            record = {"image_and_text_weights": weights, "image_preprocessing": preprocessing,
                      "prompt_set": prompt_set.strategy_id, "template_count": len(prompt_set.templates),
                      "metrics": {**{name: metrics[name] for name in
                                     ("top1_accuracy", "mean_per_class_accuracy", "macro_f1")},
                                  "per_class_recall": {name: values["recall"]
                                                       for name, values in metrics["per_class"].items()},
                                  "confusion_matrix": metrics["confusion_matrix"]}}
            if key == "paper_ensemble":
                # Paired sidecars for R19; the single-prompt ablation stays aggregate-only.
                record["prediction_artifact"] = write_predictions(
                    path.with_name(f"{path.stem}_{arm}.predictions.jsonl"), item_ids, targets, predicted,
                    bundle.class_names, expected_metrics=metrics)
            arms[arm_id] = record

    text_cosine = {key: float(np.min(np.sum(text_weights[("openai", key)] * text_weights[("st", key)], axis=1)))
                   for key in prompt_sets}
    image_cosine = {preprocessing: float(np.min(np.sum(
        image_features[("openai", preprocessing)] * image_features[("st", preprocessing)], axis=1)))
        for preprocessing in ("openai", "hf")}
    result = {
        "schema_version": 1,
        "task": "R05",
        "run_id": f"{dataset}_{split}_r05_openai_reproduction_{timestamp}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reproduce zero-shot ViT-B/32 with openai/CLIP and attribute the gap to the paper; "
                   "no setting is selected from these results.",
        "data_kind": "benchmark" if limit is None else "smoke_subset",
        "dataset": {"id": dataset, "version": bundle.version, "source": bundle.source, "split": split,
                    "count": count, "class_names": bundle.class_names,
                    "split_indices_sha256": hashlib.sha256(",".join(
                        str(index) for index in bundle.split_indices[:count]).encode("ascii")).hexdigest()},
        "models": {"openai": openai_info,
                   "sentence_transformers": {"id": config["model"]["id"], "revision": config["model"]["revision"],
                                             "image_processor": json.loads(json.dumps(
                                                 hf_processor.to_dict(), default=str))}},
        "prompts": {key: {"id": value.strategy_id, "source": value.source, "templates": list(value.templates)}
                    for key, value in prompt_sets.items()},
        "arms": arms,
        "diagnostics": {
            "pixel_difference_openai_vs_hf_preprocessing": pixel_difference.summary(),
            "min_image_embedding_cosine_openai_vs_st_weights": image_cosine,
            "min_class_text_embedding_cosine_openai_vs_st_weights": text_cosine,
            "project_pipeline_equals_clip_eval_encoder": project_check,
            "paired_vs_openai_official": {arm_id: paired_comparison(targets, predictions[REFERENCE_ARM], value)
                                          for arm_id, value in predictions.items() if arm_id != REFERENCE_ARM},
        },
        "references": {
            "paper_zero_shot_top1": {"value": 0.913, "source": "Radford et al. 2021, arXiv 2103.00020v1 Table 11"}
            if dataset == "cifar10" else None,
            "historical_project_baseline_top1": {
                "value": 0.8982, "run_id": "cifar10_final_test_20261120T174904Z"} if dataset == "cifar10" else None,
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "environment": _environment(device),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R05: zero-shot reproduction with openai/CLIP")
    parser.add_argument("--config", required=True, help="Dataset YAML under configs/eval")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Smoke run on the first N images (written to outputs/runs/)")
    parser.add_argument("--output-dir", help="Override the output directory")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        print(run_reproduction(args.config, split=args.split, batch_size=args.batch_size,
                               limit=args.limit, output_dir=args.output_dir))
    except (ConfigurationError, RuntimeError, OSError, ValueError) as exc:
        print(f"openai-reproduction: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
