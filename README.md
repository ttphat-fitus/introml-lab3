# Lab 03 — Few-shot adaptation of frozen CLIP ViT-B/32

This project uses **CLIP** (Radford et al., 2021) with the checkpoint `sentence-transformers/clip-ViT-B-32` (revision pinned in `configs/eval/*.yaml`). The CLIP encoders stay frozen throughout.

The study compares a converged linear probe, text-initialized and random-initialized SGD heads, and calibrated zero-shot/linear-probe logit mixing on CIFAR-10, Oxford-IIIT Pet and CUB-200-2011. An earlier prompt-selection experiment and a zero-shot Gradio demonstration are included as supporting work.

| Submission material | Location |
|---|---|
| Report | [report.pdf](report.pdf) |
| Dataset sources and public CUB mirror | [data/README.md](data/README.md) |
| Video presentation| [video link](https://drive.google.com/file/d/1i-veoRZMMnFf9jmkNw6zW4o6BUiNV-6C/view?usp=drive_link)|

## Results

Primary metric: top-1 accuracy (CIFAR-10, CUB) and mean per-class accuracy (Pet). Few-shot values are means over 5 seeds.

| Dataset | Zero-shot | Linear probe k=1 | Mix k=1 | Linear probe k=16 | Mix k=16 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 89.82 | 65.11 | 90.22 | 89.90 | **91.65** |
| Oxford-IIIT Pet | 88.22 | 37.62 | 88.46 | 80.50 | **90.22** |
| CUB-200-2011 | 53.05 | 27.85 | 54.93 | 69.75 | **72.19** |

## How the study works

1. **Encode once.** Each image goes through the frozen CLIP image encoder once, and the 512-d features are cached.
2. **Sample k shots.** For each k ∈ {1, 2, 4, 8, 16} and each seed 0–4, k images per class are drawn from the train split (validation and test excluded). All methods use the same draw.
3. **Fit four classifiers on the features:**
   - a converged linear probe on projected 512-dimensional features;
   - SGD started from the prompt embeddings (*text-init*);
   - the same SGD started from random weights (the control);
   - a *logit mix* of the form `(1−α)·β·cosine + α·probe logits`.
4. **Select on validation, then freeze.** The hyperparameters (C, learning rate, λ, α, β) are chosen on the validation split only. The choices are saved with hashes in `freeze.json`.
5. **Test once.** The test split is opened only after the freeze has been verified. Each configuration is scored once, and per-image predictions are saved.
6. **Analyse.** Support-seed and bootstrap confidence intervals, McNemar tests with Holm correction, ablations, figures and paired CUB error analysis.

## 1. Install

Requires [uv](https://docs.astral.sh/uv/). uv downloads Python 3.11 by itself, and the project only supports 3.11.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/ttphat-fitus/introml-lab3.git
cd introml-lab3
uv sync --locked                                     # creates .venv with the exact versions in uv.lock
```

Without uv, use `python3.11 -m venv .venv`, activate it, run `pip install -e .`, and drop the `uv run --locked` prefix from every command below.

## 2. Check the code and the reported results (saved artifacts; no dataset or model download)

All test predictions from the full runs are committed in `outputs/`. These commands recompute the report's numbers from those files:

```bash
uv run --locked python -m unittest discover -s tests
#   -> Ran 127 tests ... OK

uv run --locked python -m clip_lab.ieee_report
#   -> IEEE source checks passed (tables in docs/reports/ match the saved results)

uv run --locked python -m clip_lab.publication
#   -> Validated 303 frozen rows; 16 paired CUB examples; Pet selection diagnostic checked.

uv run --locked python -m clip_lab.results_report --check reports/final-report.md
#   -> no output, exit code 0: every table in the report matches the saved CSVs

uv run --locked clip-eval stats fewshot --output-dir outputs/tmp/stats
diff outputs/tmp/stats/fewshot-stats-summary.csv outputs/metrics/fewshot/fewshot-stats-summary.csv && echo IDENTICAL
```

## 3. Data

CIFAR-10 and Oxford-IIIT Pet download automatically into `data/cache/torchvision/`. **CUB-200-2011 must be downloaded by hand.** Get `CUB_200_2011.tgz` (MD5 `97eceeb196236b17998738112f37df78`) from the [group shared Google Drive mirror](https://drive.google.com/drive/folders/1nnbrw3yCTJrKkSgxpPktF5CK6Vxgbojj?usp=sharing) or from [CaltechDATA](https://data.caltech.edu/records/65de6-vp158), then:

```bash
mkdir -p data/cache/cub200
tar -xzf CUB_200_2011.tgz -C data/cache/cub200      # -> data/cache/cub200/CUB_200_2011/images.txt must exist
```

If `LAB3_DATA_DIR` is set, **all** datasets are read from that one folder, and CUB must then be at `$LAB3_DATA_DIR/CUB_200_2011/`. Leave it unset to use the paths above.

Sources, licenses and a mirror for the slow Oxford host are listed in [`data/README.md`](data/README.md). Every validation set is a stratified 10% of the official train split (seed 42). The official test split is never used for selection.

## 4. Run the experiments

The first run downloads the model (~0.6 GB). The code uses a CUDA GPU if one is available, otherwise MPS or the CPU.

**Single-dataset experiment.** This runs the complete Pet grid, including validation selection, into a separate folder. Feature encoding and repeated head fitting require substantially more work than saved-artifact verification:

```bash
uv run --locked clip-eval fewshot --datasets oxford_iiit_pet --output-dir outputs/tmp/pet
uv run --locked clip-eval stats fewshot --results-dir outputs/tmp/pet --datasets oxford_iiit_pet
```

The pipeline encodes the images, selects hyperparameters on validation, freezes them, and then scores the test split once. Compare `outputs/tmp/pet/fewshot-test.csv` with the Pet rows of `outputs/metrics/fewshot/fewshot-test.csv`.

**Full reproduction, in order:**

| Step | Command |
|---|---|
| Prompt study: select on validation, then test | `uv run --locked clip-eval select --config configs/eval/cifar10.yaml`<br>`uv run --locked clip-eval final --config configs/eval/cifar10.yaml --selection outputs/metrics/cifar10/selection_validation_<run-id>.json`<br>(repeat with `oxford_iiit_pet.yaml`) |
| Few-shot grid (3 datasets × k ∈ {1,2,4,8,16} × 5 seeds) | `uv run --locked clip-eval fewshot` |
| Statistics | `uv run --locked clip-eval stats fewshot` |
| Ablations | `uv run --locked clip-eval fewshot --config configs/experiments/ablation-fixed-alpha.yaml`<br>`uv run --locked clip-eval fewshot --config configs/experiments/ablation-single-prompt.yaml`<br>`uv run --locked clip-eval stats ablation --variant fixed_alpha=outputs/metrics/ablation/fixed_alpha --variant single_prompt=outputs/metrics/ablation/single_prompt` |
| Figures | `uv run --locked python -m clip_lab.fewshot_reporting` |
| Verified CUB report figures | `uv run --locked python -m clip_lab.report_figures --cub-root data/cache/cub200/CUB_200_2011` |
| Report tables | `uv run --locked python -m clip_lab.results_report --update-report reports/final-report.md` |

- `clip-eval fewshot` skips cells that already have results. Use a fresh `--output-dir outputs/tmp/<name>` for an independent rerun. Preserve the supplied frozen results as reference evidence.
- The committed results were produced on Kaggle with [`notebooks/r20_fewshot_kaggle.ipynb`](notebooks/r20_fewshot_kaggle.ipynb) and [`notebooks/r21_ablation_kaggle.ipynb`](notebooks/r21_ablation_kaggle.ipynb). A GPU is recommended for the full grid. For Google Colab, use [`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb).

## 5. Demo

```bash
uv run --locked clip-gallery --count-per-class 3   # build a small Pet gallery (train images only)
uv run --locked python app.py                       # open the URL printed by Gradio
```

The demo has zero-shot classification of an uploaded image and text/image search over the gallery.

## 6. Repository layout

```text
configs/              dataset configs, prompts, few-shot protocol and grids
src/clip_lab/         model, data, evaluation, statistics, reporting
src/clip_lab/fewshot/ k-shot sampling, classifiers, validation selection, test runner
tests/                unit tests
notebooks/            Colab and Kaggle notebooks
outputs/              committed results (JSON/CSV, per-image predictions) and figures
reports/              detailed results, paper analysis and protocols (final-report.md, paper-review.md, ...)
docs/reports/         IEEE LaTeX source of report.pdf (main.tex, sections/, tables/, references.bib)
docs/                 contribution summary (project-board.md) and few-shot API guide
app.py                demo
```

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| CUB `FileNotFoundError` | Check that `data/cache/cub200/CUB_200_2011/images.txt` exists and that `LAB3_DATA_DIR` is unset |
| Oxford-IIIT Pet download hangs | Use the mirror in `data/README.md` |
| `clip-eval fewshot` finishes instantly | The cells already exist: use a fresh `--output-dir outputs/tmp/...` |
| Error about a different freeze manifest | The output folder holds another selection's results: use a new `--output-dir` |
| GPU out of memory | Add `--batch-size 16` |

## 8. Contributors

Contributors: Nguyễn Trung Hiếu, Trần Đình Khoa, Trịnh Tấn Phát, Lê Minh Đức and Lại Minh Thông. The [contribution summary](docs/project-board.md) maps responsibilities to implementation and report artifacts.

The supported installation uses Python 3.11 and `uv.lock`. Recorded Kaggle model runs used a different environment (including Python 3.13), documented in the report. Checking saved predictions is distinct from reproducing model execution and does not establish hardware-independent numerical equivalence.

**References:** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, CNS-TR-2011-001.
