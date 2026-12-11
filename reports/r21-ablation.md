# Component ablation study

Recorded results: [ablation tables](../outputs/metrics/ablation/ablation-table.md), `ablation-summary.csv`, `ablation-per-seed.csv` and `ablation-config.json` under `outputs/metrics/ablation/`. The main and variant runs are complete; the files preserve the corresponding selections, environment and predictions.

## Question

The few-shot improvement has two components, both built on the validation-selected **starting prompt** of each dataset (`starting_prompts` in `configs/fewshot/protocol-v1.yaml`):

- `text_init_sgd`: 200 SGD updates of a linear head initialized from the zero-shot text classifier W.
- `logit_mix`: `(1-α)·β·cosine(W) + α·logit_LP`, with α and β selected on validation.

How much of the gain does each component contribute? Each ablation removes exactly one component and keeps everything else frozen.

## Setup

All runs reuse the few-shot runner (`clip-eval fewshot`) and the main-grid protocol: `sentence-transformers/clip-ViT-B-32@327ab672…`, projected L2-normalized 512-d features, k ∈ {1, 2, 4, 8, 16}, seeds 0–4, the same k-shot samples (`sample_k_shot`, support seeds 0–4; validation split seed 42), hyperparameters selected once per dataset on the validation partition and then frozen, each test cell scored once. Primary metric: top-1 accuracy (CIFAR-10, CUB-200) and mean per-class accuracy (Oxford-IIIT Pet).

| Component removed | Full method | Ablation | Source of the ablation |
|---|---|---|---|
| Text initialization | `text_init_sgd` | `random_init_sgd` (same optimizer, budget and selected lr/λ) | Main grid |
| Mixing reduced to few-shot only (α = 1) | `logit_mix` | `linear_probe` | Main grid |
| Mixing reduced to zero-shot only (α = 0) | `logit_mix` | `zero_shot` (k = 0) | Main grid |
| Selecting α on validation | `logit_mix` | `logit_mix` with α = 0.5 fixed, β still selected in {1, 10, 100} | new run, `configs/experiments/ablation-fixed-alpha.yaml` |
| Starting prompt replaced by the single prompt `"a photo of a {}."` | `zero_shot`, `text_init_sgd`, `logit_mix` | same arms, hyperparameters re-selected on validation | new run, `configs/experiments/ablation-single-prompt.yaml` |

The two new protocols (`configs/fewshot/ablation-*.yaml`) are copies of `protocol-v1.yaml` that differ in exactly one key (plus `protocol_id`); a unit test checks this. The single-prompt run also re-runs `linear_probe` as a control: the probe does not use the prompt, so its predictions must equal the main grid's.

Statistics (`clip-eval stats ablation`, paired-statistics implementation): for every (dataset, k, seed), a paired comparison on the same test examples. Δ = ablated − full, so a negative Δ means the removed component helps. Each row has a paired bootstrap interval (10,000 resamples) and an exact McNemar test; p-values are Holm-corrected within each dataset (the linear-probe control is its own family). The summary reports mean ± std over seeds for both sides, the mean Δ with a Student-t 95% interval over the 5 seeds, the number of seeds where the full method is better, and the number of seeds significant after Holm. The α × β sensitivity table comes from the main-grid validation selection (`selection/selection.json`), not from test data.

## Results

- Random initialization lowers performance relative to text initialization under the matched finite budget.
- Removing the zero-shot contribution loses much of the low-shot recovery. Removing the learned contribution also loses gains, with weaker evidence at the smallest CIFAR-10/Pet support sizes.
- Fixing alpha at 0.5 reproduces full results when that value was already selected. On Pet at four shots, the mean change is -1.76 pp MPCA, with seed CI [-2.31, -1.21] pp and five Holm-significant seeds in favor of the full method.
- The generic prompt lowers zero-shot performance by 1.49 pp on CIFAR-10, 3.42 pp MPCA on Pet and 1.28 pp on CUB.

The linked tables provide all cells and paired statistical outcomes.

## Discussion

The initialization comparison isolates the starting weights within a fixed optimizer budget. The prompt ablation also reselects hyperparameters, so it combines wording sensitivity with selection sensitivity. Endpoint ablations describe the contribution of each score source; unchanged fixed-alpha cells do not imply that calibration is generally unnecessary.

## Checks

- `single_prompt/linear_probe` equals main-grid `linear_probe` (prediction agreement 1 in every cell).
- `single_prompt/zero_shot` on CIFAR-10 ≈ 88.33% top-1 (the reproduction experiment's `project_pipeline__single_prompt` arm).
- `fixed_alpha` at the k where the main grid already selected α = 0.5 (CIFAR-10 k = 1, 2, 8; Pet k = 1, 2, 16; CUB k = 1, 4): if the same β is selected, Δ is exactly 0.

## Limitations

- On CUB-200 the starting prompt `field_guide` is already a single template, so the single-prompt ablation measures "generic prompt vs tuned prompt", not "removing the ensemble".
- The fixed-α ablation still selects β on validation, so it removes only the choice of α.
- The validation partition is small (10% of the official training split), so selected settings can be noisy; seeds share the same validation and test sets.
- Numbers are not comparable across datasets (different metrics, class counts and difficulty); compare Δ within a dataset.
