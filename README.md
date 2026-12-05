# Lab 03 — CLIP prompt study and demo

This repository compares zero-shot prompt strategies for `sentence-transformers/clip-ViT-B-32` and provides a local image/text search demo. The selected model revision and the OpenAI paper-release prompt revision are pinned in the configs.

## Research question

Does a small task-aware prompt set, averaged in embedding space, improve validation-selected zero-shot classification over the prompts released with CLIP? The study compares general-object CIFAR-10 with fine-grained Oxford-IIIT Pet. It uses validation labels to select a prompt strategy, then evaluates the frozen strategy and paper-aligned baseline on the official test split. No model weights are fine-tuned.

The original paper’s metrics are reported as external context. Results from this repository use the selected B-32 checkpoint and are not an exact reproduction of every original CLIP result.

## Current result snapshot

Validation selected `thumbnail` for CIFAR-10 and `task_aware_ensemble` for Oxford-IIIT Pet. On the official test splits, CIFAR-10 changed from 89.82% to 89.67% top-1 accuracy (−0.15 percentage points), while Oxford-IIIT Pet changed from 87.54% to 88.42% (+0.87 points). Macro-F1 deltas were −0.15 points and +1.28 points, respectively. The task-aware prompts helped on Oxford-IIIT Pet but not CIFAR-10; the report preserves both outcomes.

Full metrics and run provenance are in `outputs/metrics/<dataset>/`; report-ready tables and the comparison figure are in `outputs/metrics/` and `outputs/figures/`. The paper’s zero-shot ViT-B/32 figures (Radford et al., arXiv Table 11: 91.3% top-1 on CIFAR-10 and 87.0% mean per-class accuracy on Oxford-IIIT Pet) are kept as separate external references in [paper-reference-results.csv](reports/paper-reference-results.csv). The project’s CIFAR-10 baseline is 1.48 points below the paper (89.82% vs. 91.3%); its Oxford-IIIT Pet baseline is 0.25 points above it when measured with the paper’s metric (87.25% vs. 87.0% mean per-class accuracy). The 95.1% CIFAR-10 figure is the paper’s linear probe result (Table 10), not a zero-shot result, and is not used as a reference here.

## Environment setup

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

### Google Colab

Open [`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb) in Colab (Runtime → T4 GPU) and run the cells in order. Colab uses Python 3.12, so the notebook installs the package with `pip install --ignore-requires-python -e .` on top of Colab's CUDA build of PyTorch; the editable install is required because configs are resolved relative to the source tree. It stores datasets on Google Drive through `LAB3_DATA_DIR`, while model files stay in Colab's local Hugging Face cache. It checks the CIFAR-10 validation baseline against the recorded result. For the exact locked environment, use the `uv sync --locked` cell at the end of the notebook.

## Week 2 few-shot method layer

The shared method APIs now provide nested k-shot sampling, a converged linear-probe reference, matched random/text initialization and calibrated logit mixing. Selection uses validation only and exports a content-identified freeze plus paired per-example predictions. The [protocol](reports/fewshot-protocol.md) defines the study; the [handoff guide](docs/fewshot-handoff.md) documents cache/runner/statistics integration.

```bash
uv run --locked python -m unittest discover -s tests -v
uv run --locked python examples/fewshot_handoff.py --synthetic
```

The example checks the complete handoff with explicitly synthetic inputs. Its scores are not CLIP benchmark results. R13 image caching is integrated: `python -m clip_lab.fewshot.cache` prepares a verified train/validation bundle for real runs; see the [handoff commands](docs/fewshot-handoff.md#reproduce-correctness-evidence). R18 adds `clip-eval fewshot` (see below). R19 adds `clip-eval stats` (see below). New zero-shot runs also save prediction JSONL sidecars; historical aggregate-only artifacts remain readable but cannot support paired statistics.

The first inference command downloads the pinned model revision to the Hugging Face cache. The first dataset command downloads the selected dataset into `data/cache/torchvision`. See [data/README.md](data/README.md) for source, split, attribution, and usage notes. Override the dataset root with `LAB3_DATA_DIR` if needed. For CUB-200-2011 (R10/R27), download `CUB_200_2011.tgz` from CaltechDATA or the [group shared Google Drive mirror](https://drive.google.com/drive/folders/1nnbrw3yCTJrKkSgxpPktF5CK6Vxgbojj?usp=sharing) and extract it into `data/cache/cub200/CUB_200_2011/`.

## Evaluation workflow

Run the baseline on validation data first:

```bash
uv run clip-eval baseline --config configs/eval/cifar10.yaml --split validation
uv run clip-eval baseline --config configs/eval/oxford_iiit_pet.yaml --split validation
```

Select a candidate prompt using validation data only:

```bash
uv run clip-eval select --config configs/eval/cifar10.yaml
uv run clip-eval select --config configs/eval/oxford_iiit_pet.yaml
```

Each selection command writes a JSON file under `outputs/metrics/<dataset>/`. After the selected strategy is frozen, evaluate it alongside the paper-aligned project baseline on the official test split. Replace the example path with the selection JSON produced above:

```bash
uv run clip-eval final \
  --config configs/eval/cifar10.yaml \
  --selection outputs/metrics/cifar10/selection_validation_<run-id>.json

uv run clip-eval final \
  --config configs/eval/oxford_iiit_pet.yaml \
  --selection outputs/metrics/oxford_iiit_pet/selection_validation_<run-id>.json
```

The final result JSON includes top-1 accuracy, macro-F1, per-class metrics, confusion matrix, dataset/model/prompt provenance, split indices, environment, runtime, and metric deltas. A companion `_per_class.csv` is written for individual baseline runs.

Few-shot test grid (R18). Hyperparameters are selected once per dataset on validation only, then frozen. Each test cell is scored once with the frozen settings. Grid in `configs/experiments/fewshot.yaml`:

```bash
uv run clip-eval fewshot --dry-run                                   # print the grid, load nothing
uv run clip-eval fewshot --datasets cifar10 --k 1 --seeds 0          # small subset
uv run clip-eval fewshot --cache-root data/cache/features-v2 --force # recompute existing cells
```

`--datasets/--k/--seeds/--methods` only restrict the test cells. Selection always uses the full protocol. A cell that already has results is skipped unless `--force` is given. Results go to `outputs/metrics/fewshot/fewshot-test.csv`, with one JSON + predictions JSONL per row under `<dataset>/test/`, and run info goes in `runs/`.

Statistics (R19). `clip-eval stats` reads saved result JSONs and their `.predictions.jsonl` sidecars; it loads no model or data. It reports percentile-bootstrap 95% CIs over test examples, paired bootstrap CIs of the metric difference, exact McNemar tests with Holm correction, and Student-t CIs over the five few-shot seeds. The metric is each dataset's primary metric from the protocol. Aggregate-only historical results are listed as unavailable.

```bash
uv run clip-eval stats fewshot                       # -> outputs/metrics/fewshot/fewshot-stats-{rows,per-seed,summary}.csv
uv run clip-eval stats prompts --results outputs/metrics/*/final_test_*.json \
    outputs/metrics/cifar10/r05_openai_reproduction_test_*.json   # -> outputs/metrics/prompt-stats.csv
```

Few-shot comparisons (delta = other − reference): text-init vs linear probe, logit mix vs linear probe, text-init vs random-init (initialization only), and each method vs zero-shot.

- `k=0` is one zero-shot cell per dataset, regardless of seed or method. The full grid is 3 × (1 + 5 k × 5 seeds × 3 methods) = **228 cells**.
- **Each `init` cell writes 2 rows**, `arm=text_init_sgd` and `arm=random_init_sgd` (the random-init control, same frozen SGD settings). So the CSV has **303 rows**. Filter on `method` + `arm`, not on `method` alone.

## Local demo

Build the model-versioned image gallery from a deterministic sample of the Oxford-IIIT Pet `trainval` split; the official test images are excluded:

```bash
uv run clip-gallery --count-per-class 3
```

Launch the local Gradio app:

```bash
uv run python app.py
```

Open the local address printed by Gradio. The app supports zero-shot classification for an uploaded image and candidate labels, plus text-to-image and image-to-image search over the local gallery. Scores are relative similarities, not calibrated probabilities. Uploaded images are used for inference and are not added to the gallery.

## Project map

```text
configs/eval/           Dataset and model revisions
configs/prompts/        Pinned paper-release class names and templates
configs/experiments/    Preregistered prompt candidates and selection metric
data/README.md          Dataset source and local data policy
docs/project-board.md   Five-member owners, reviewers, milestones, gates
reports/paper-review.md Paper fact sheet and related work
reports/research-protocol.md
reports/final-report.md Final Lab 03 report and measured results
src/clip_lab/           Shared model, dataset, evaluation, and gallery code
outputs/metrics/        Compact JSON/CSV experiment results
openspec/changes/       Proposal, behavior specs, design, implementation tasks
```

Downloaded data, model caches, gallery images, and image embeddings stay local and are ignored by Git. Keep report tables/figures and compact metric outputs in the repository when preparing the hand-in.

## Lab report and team plan

The paper review includes the problem, method, results, dataset/source notes, limitations, and CoOp/CoCoOp related work. The experiment protocol and team review gates are in [reports/research-protocol.md](reports/research-protocol.md); owners and relative milestones are in [docs/project-board.md](docs/project-board.md). Replace Member 1–5 with actual names at kickoff and keep the sign-off record current.
