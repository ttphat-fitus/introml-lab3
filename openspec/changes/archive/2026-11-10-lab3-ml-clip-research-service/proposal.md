## Why

The team needs a reproducible Lab 03 project that connects a defensible paper review to a small, measurable research extension and a working demonstration. Starting with CLIP gives the group an ICML 2021 A* paper, released code and weights, and a tractable pretrained baseline in `sentence-transformers/clip-ViT-B-32` without requiring the team to reproduce web-scale pretraining.

## What Changes

- Establish a Python repository workflow for paper notes, data, experiments, evaluation outputs, and a small inference service.
- Run a paper-aligned zero-shot CLIP baseline using the released prompt sets where available, then test whether domain-aware prompt wording and prompt ensembling improve classification accuracy on fixed public benchmarks.
- Track dataset versions/splits, model revision, prompt set, metrics, and runtime so results can be repeated and compared against the baseline.
- Build a simple application after the evaluation pipeline works, exposing image-to-text or text-to-image search and zero-shot classification with the selected model.
- Organize work for five members around paper review, data/baseline, research experiments, service, and integration/reporting, with shared review gates.

## Capabilities

### New Capabilities
- `reproducible-clip-evaluation`: Run and compare a fixed zero-shot baseline and prompt experiments for CLIP across agreed public datasets, preserving configuration and metric outputs.
- `clip-demo-service`: Use the evaluated pretrained model through a small service for zero-shot classification and cross-modal image/text search.

### Modified Capabilities
- None.

## Impact

- Adds repository conventions and Python tooling for reproducible experiments, data handling, reports, and a lightweight service/UI.
- Uses `sentence-transformers/clip-ViT-B-32` as the primary model; image support requires the Sentence Transformers image dependencies and PyTorch.
- Evaluation results depend on fixed dataset versions/splits, prompt wording, compute, and exact model revision; the project will record these rather than claim to reproduce the paper's 400-million-pair pretraining.
- Expected artifacts include paper notes, experiment configs/results, plots/tables, application code, and the Lab 03 report/presentation material.
