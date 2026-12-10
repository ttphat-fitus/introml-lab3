# Implementation architecture

The package evaluates frozen CLIP representations, fits lightweight classification heads and derives statistics from saved predictions. The Gradio application is a separate consumer of the same embedding model.

## Repository structure

| Location | Purpose |
|---|---|
| `configs/eval/` | Datasets, official splits and pinned model revision |
| `configs/prompts/` | Paper-release class names and templates |
| `configs/experiments/` | Prompt candidates, experiment paths and ablation settings |
| `configs/fewshot/` | Sampling, optimizer grids and selection rules |
| `src/clip_lab/` | Loading, model wrapper, caching, evaluation and statistics |
| `src/clip_lab/fewshot/` | Feature contracts, sampling, fitting, selection and frozen tests |
| `outputs/metrics/` | Recorded metrics, selections and paired predictions |
| `docs/reports/` | IEEE report source, tables and figures |
| `tests/` | Behavioral and evidence-consistency checks |

## Model and preprocessing

`model.py` wraps the pinned `sentence-transformers/clip-ViT-B-32` checkpoint. Image and text encoders produce projected 512-dimensional embeddings. The wrapper normalizes rows before classification or retrieval. Image preprocessing follows the configured model processor; its actual settings are recorded in cache metadata. The model parameters remain frozen during all few-shot experiments.

For a class with multiple prompts, the pipeline normalizes each text embedding, averages them and normalizes the average. Zero-shot classification takes the maximum image–text cosine score. Similarity values are ranking signals and should not be presented as calibrated probabilities.

## Data flow

1. `datasets.py` preserves official train/test membership and creates a stratified validation partition from training data.
2. `features.py` encodes images into cached arrays with stable IDs, targets and preprocessing/model identities.
3. `fewshot/cache.py` prepares the selection bundle containing training-pool features, validation features and class-aligned text weights.
4. `fewshot/sampling.py` draws nested class-balanced support sets. Stable IDs make draws independent of cache row order.
5. `fewshot/classifiers.py` fits the converged logistic probe or the matched initialization arms and computes mixed logits.
6. `fewshot/selection.py` chooses hyperparameters on validation and saves the frozen settings.
7. `fewshot/runner.py` validates identities before scoring the official test partition.
8. `predictions.py` saves per-image outputs with digests. `statistics.py` computes paired comparisons without loading the model.
9. `results_report.py`, `fewshot_reporting.py`, `publication.py`, `report_figures.py` and `ieee_report.py` validate or generate publication artifacts.

## Classification heads

| Arm | Definition | Selection |
|---|---|---|
| Zero-shot | Cosine with normalized text rows | Starting prompt fixed before few-shot testing |
| Linear probe | L2 logistic regression with intercept, L-BFGS | Regularization selected on validation |
| Text-init | Linear weights initialized from text rows | Shared learning rate/penalty with random-init |
| Random-init | Seeded Gaussian rows normalized to unit length | Same objective, samples and budget as text-init |
| Logit mix | `(1-alpha) * beta * cosine + alpha * LP_logits` | Alpha/beta selected after probe regularization |

The initialization arms use CPU float64 full-batch SGD, zero bias initially, no momentum and exactly 200 updates. The loss is mean cross-entropy plus `lambda/2 * ||W||²`; the bias is unregularized. The initialization comparison isolates initialization within this budget. A comparison with the converged L-BFGS probe also changes the optimizer and budget.

## Identity and leakage controls

Training-pool and validation IDs are disjoint. Neither selection nor support sampling uses official test images. The feature contract covers dataset version, class order, checkpoint revision, processor settings, prompt strings and array identities. Frozen selections preserve sampled IDs and settings. Reuse with incompatible identities is rejected; missing provenance cannot be reconstructed by adding guessed metadata.

The sampler uses prefixes of a seeded class-specific permutation. Thus a fixed seed's one-shot support is contained in its two-shot support, and so on. All arms share the same support at a fixed dataset, seed and shot count.

## Statistics and result interpretation

Saved JSONL predictions contain `sample_id`, `y_true` and `y_pred`. Pairing aligns stable IDs and verifies classes, ground truth and digests. Confusion matrices alone cannot reconstruct paired errors.

The analysis separates support-seed variability from test-image bootstrap uncertainty. Exact McNemar tests use per-image top-1 correctness; Holm correction is applied within the specified dataset/family. Pet's primary metric is MPCA, so its McNemar test is not an MPCA-specific significance test. Five support seeds reuse the same validation and test sets.

## Entry points

| Command/module | Purpose |
|---|---|
| `clip-eval baseline` | Paper-aligned project zero-shot baseline |
| `clip-eval select` / `final` | Validation prompt selection and frozen test comparison |
| `clip-eval fewshot` | Few-shot selection and evaluation |
| `clip-eval stats` | Paired statistics for few-shot, prompts or ablations |
| `python -m clip_lab.openai_reproduction` | Controlled official-model reproduction |
| `python -m clip_lab.publication` | Validate the 303-row main grid and paired diagnostics |
| `python -m clip_lab.results_report` | Generate/check Markdown result blocks |
| `python -m clip_lab.ieee_report` | Validate/package IEEE sources |
| `clip-gallery` / `python app.py` | Build a training-image gallery and start the demo |

See the [README](README.md) for executable commands and [method API](docs/fewshot-handoff.md) for feature-bundle examples. The demo performs zero-shot classification/retrieval and does not use the evaluated few-shot heads.
