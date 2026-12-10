# Frozen CLIP few-shot adaptation: detailed results

This document provides machine-checked supporting results for the [scientific report](../report.pdf) and [IEEE source](../docs/reports/main.tex). The report is the concise presentation; this document retains full numerical tables and evidence paths. Hidden block identifiers are stable generator interfaces, not task-management requirements.

## 1. Study and reference paper

Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021, PMLR 139:8748–8763. ICML is A* in CORE2021. See the [paper analysis](paper-review.md) for primary sources and the distinction between arXiv and PMLR supplementary table numbering.

We evaluate frozen projected 512-dimensional CLIP ViT-B/32 features on CIFAR-10, Oxford-IIIT Pet and CUB-200-2011. The project probe uses projected features and is not an exact reproduction of the paper's pre-projection linear-probe protocol. The model revision is `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`.

## 2. Experimental protocol

Use five support sizes (1, 2, 4, 8, 16) and support seeds 0–4. Validation is a stratified 10% holdout of official training data (split seed 42). Support sets are nested within a seed and shared across methods. Hyperparameters are selected on validation and frozen before official test scoring. Earlier zero-shot results were already observed; the new few-shot settings were not selected from those test scores.

The four fitted arms are a converged L2 logistic probe, matched text-initialized/random-initialized SGD heads, and a mixture of zero-shot cosines with converged-probe logits. Both initialization arms use 200 full-batch updates and a shared learning-rate/penalty selected by their pooled validation mean. Exact grids and prompts are specified in the [protocol](fewshot-protocol.md).

CIFAR-10 and CUB use top-1 accuracy; Pet uses MPCA. Seed intervals summarize support-draw variation. Test-image bootstrap intervals condition on a fitted model. McNemar tests per-image top-1 correctness, including on Pet, and is therefore not an MPCA-specific test. Seeds share validation/test populations. Absolute dataset scores must not be used as a direct performance ranking.

## 3. Main results

<!-- BEGIN R24:main-cifar10 -->

**CIFAR-10 — top-1 accuracy.** Few-shot cells give mean ± sample SD over 5 seeds and a 95% Student-t seed CI. Bootstrap is the 95% percentile CI based on 10,000 test-image resamples per run. The few-shot bootstrap span runs from the smallest lower bound to the largest upper bound across seeds. The validation split seed is 42.

| Arm | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 89.82%<br>Bootstrap [89.22%, 90.39%] | — | — | — | — | — |
| Linear probe | — | 65.11% ± 6.62%<br>Seed [56.88%, 73.33%]<br>Bootstrap span [55.71%, 74.05%] | 76.03% ± 4.42%<br>Seed [70.54%, 81.51%]<br>Bootstrap span [69.82%, 81.68%] | 83.99% ± 1.96%<br>Seed [81.56%, 86.42%]<br>Bootstrap span [81.10%, 87.23%] | 87.91% ± 1.37%<br>Seed [86.21%, 89.60%]<br>Bootstrap span [85.61%, 89.78%] | 89.90% ± 0.88%<br>Seed [88.80%, 90.99%]<br>Bootstrap span [88.19%, 91.81%] |
| Text-init SGD | — | 76.70% ± 4.34%<br>Seed [71.31%, 82.09%]<br>Bootstrap span [71.34%, 82.59%] | 83.42% ± 3.21%<br>Seed [79.44%, 87.41%]<br>Bootstrap span [77.57%, 87.05%] | 83.99% ± 2.25%<br>Seed [81.19%, 86.78%]<br>Bootstrap span [80.94%, 87.10%] | 87.88% ± 0.89%<br>Seed [86.77%, 88.99%]<br>Bootstrap span [85.89%, 89.26%] | 89.24% ± 0.58%<br>Seed [88.52%, 89.95%]<br>Bootstrap span [87.88%, 90.69%] |
| Random-init SGD | — | 62.90% ± 6.02%<br>Seed [55.43%, 70.37%]<br>Bootstrap span [55.29%, 70.95%] | 73.06% ± 4.66%<br>Seed [67.26%, 78.85%]<br>Bootstrap span [65.75%, 78.20%] | 83.07% ± 2.33%<br>Seed [80.18%, 85.95%]<br>Bootstrap span [79.72%, 86.28%] | 87.36% ± 0.90%<br>Seed [86.23%, 88.48%]<br>Bootstrap span [85.32%, 88.70%] | 88.84% ± 0.63%<br>Seed [88.05%, 89.62%]<br>Bootstrap span [87.28%, 90.28%] |
| Logit mix | — | 90.22% ± 0.38%<br>Seed [89.75%, 90.70%]<br>Bootstrap span [89.26%, 91.43%] | 90.51% ± 0.24%<br>Seed [90.21%, 90.82%]<br>Bootstrap span [89.63%, 91.38%] | 90.70% ± 0.28%<br>Seed [90.35%, 91.05%]<br>Bootstrap span [89.80%, 91.54%] | 91.29% ± 0.40%<br>Seed [90.79%, 91.78%]<br>Bootstrap span [90.24%, 92.43%] | 91.65% ± 0.34%<br>Seed [91.23%, 92.07%]<br>Bootstrap span [90.77%, 92.61%] |

Source: `outputs/metrics/fewshot/fewshot-test.csv`, `outputs/metrics/fewshot/fewshot-stats-rows.csv`, `outputs/metrics/fewshot/fewshot-stats-summary.csv`, `outputs/metrics/fewshot/fewshot-stats-config.json`, `outputs/metrics/fewshot/cifar10/selection/freeze.json`.

<!-- END R24:main-cifar10 -->

<!-- BEGIN R24:main-oxford_iiit_pet -->

**Oxford-IIIT Pet — mean per-class accuracy.** Few-shot cells give mean ± sample SD over 5 seeds and a 95% Student-t seed CI. Bootstrap is the 95% percentile CI based on 10,000 test-image resamples per run. The few-shot bootstrap span runs from the smallest lower bound to the largest upper bound across seeds. The validation split seed is 42.

| Arm | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 88.22%<br>Bootstrap [87.25%, 89.17%] | — | — | — | — | — |
| Linear probe | — | 37.62% ± 3.90%<br>Seed [32.78%, 42.47%]<br>Bootstrap span [30.28%, 43.73%] | 49.42% ± 1.50%<br>Seed [47.57%, 51.28%]<br>Bootstrap span [46.38%, 52.71%] | 64.44% ± 1.61%<br>Seed [62.44%, 66.44%]<br>Bootstrap span [61.14%, 68.33%] | 74.10% ± 1.06%<br>Seed [72.79%, 75.41%]<br>Bootstrap span [71.47%, 76.86%] | 80.50% ± 0.65%<br>Seed [79.69%, 81.30%]<br>Bootstrap span [78.39%, 82.45%] |
| Text-init SGD | — | 74.92% ± 1.90%<br>Seed [72.56%, 77.28%]<br>Bootstrap span [71.01%, 78.09%] | 58.41% ± 1.40%<br>Seed [56.67%, 60.14%]<br>Bootstrap span [55.30%, 61.91%] | 69.19% ± 1.30%<br>Seed [67.58%, 70.80%]<br>Bootstrap span [66.15%, 72.45%] | 74.92% ± 1.24%<br>Seed [73.38%, 76.46%]<br>Bootstrap span [71.98%, 77.70%] | 78.64% ± 0.80%<br>Seed [77.65%, 79.63%]<br>Bootstrap span [76.37%, 80.99%] |
| Random-init SGD | — | 20.72% ± 3.26%<br>Seed [16.68%, 24.77%]<br>Bootstrap span [16.03%, 26.74%] | 48.16% ± 1.34%<br>Seed [46.50%, 49.83%]<br>Bootstrap span [45.07%, 51.13%] | 58.45% ± 1.00%<br>Seed [57.22%, 59.69%]<br>Bootstrap span [55.82%, 61.06%] | 65.54% ± 1.01%<br>Seed [64.28%, 66.80%]<br>Bootstrap span [63.01%, 68.00%] | 70.15% ± 0.87%<br>Seed [69.06%, 71.23%]<br>Bootstrap span [67.43%, 72.52%] |
| Logit mix | — | 88.46% ± 0.33%<br>Seed [88.05%, 88.88%]<br>Bootstrap span [87.13%, 89.94%] | 88.77% ± 0.28%<br>Seed [88.42%, 89.11%]<br>Bootstrap span [87.42%, 90.12%] | 89.34% ± 0.72%<br>Seed [88.44%, 90.24%]<br>Bootstrap span [87.72%, 91.48%] | 89.97% ± 0.34%<br>Seed [89.54%, 90.39%]<br>Bootstrap span [88.73%, 91.35%] | 90.22% ± 0.34%<br>Seed [89.80%, 90.65%]<br>Bootstrap span [88.93%, 91.56%] |

Source: `outputs/metrics/fewshot/fewshot-test.csv`, `outputs/metrics/fewshot/fewshot-stats-rows.csv`, `outputs/metrics/fewshot/fewshot-stats-summary.csv`, `outputs/metrics/fewshot/fewshot-stats-config.json`, `outputs/metrics/fewshot/oxford_iiit_pet/selection/freeze.json`.

<!-- END R24:main-oxford_iiit_pet -->

<!-- BEGIN R24:main-cub200 -->

**CUB-200-2011 — top-1 accuracy.** Few-shot cells give mean ± sample SD over 5 seeds and a 95% Student-t seed CI. Bootstrap is the 95% percentile CI based on 10,000 test-image resamples per run. The few-shot bootstrap span runs from the smallest lower bound to the largest upper bound across seeds. The validation split seed is 42.

| Arm | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 53.05%<br>Bootstrap [51.76%, 54.32%] | — | — | — | — | — |
| Linear probe | — | 27.85% ± 1.43%<br>Seed [26.08%, 29.63%]<br>Bootstrap span [24.77%, 31.05%] | 39.34% ± 1.39%<br>Seed [37.61%, 41.07%]<br>Bootstrap span [36.28%, 41.92%] | 51.96% ± 0.58%<br>Seed [51.25%, 52.68%]<br>Bootstrap span [49.83%, 53.78%] | 62.40% ± 0.21%<br>Seed [62.14%, 62.66%]<br>Bootstrap span [60.86%, 63.93%] | 69.75% ± 0.15%<br>Seed [69.56%, 69.94%]<br>Bootstrap span [68.42%, 71.14%] |
| Text-init SGD | — | 42.34% ± 1.32%<br>Seed [40.70%, 43.99%]<br>Bootstrap span [39.59%, 45.69%] | 48.65% ± 0.82%<br>Seed [47.63%, 49.67%]<br>Bootstrap span [46.63%, 50.81%] | 48.21% ± 1.42%<br>Seed [46.45%, 49.97%]<br>Bootstrap span [45.50%, 51.21%] | 53.67% ± 0.67%<br>Seed [52.84%, 54.51%]<br>Bootstrap span [51.66%, 56.01%] | 56.97% ± 0.67%<br>Seed [56.14%, 57.81%]<br>Bootstrap span [54.52%, 58.68%] |
| Random-init SGD | — | 21.88% ± 1.57%<br>Seed [19.93%, 23.83%]<br>Bootstrap span [18.36%, 24.42%] | 26.03% ± 0.99%<br>Seed [24.81%, 27.26%]<br>Bootstrap span [23.46%, 28.43%] | 38.71% ± 0.46%<br>Seed [38.14%, 39.28%]<br>Bootstrap span [36.99%, 40.51%] | 44.26% ± 0.74%<br>Seed [43.34%, 45.18%]<br>Bootstrap span [42.04%, 46.51%] | 47.92% ± 0.81%<br>Seed [46.92%, 48.93%]<br>Bootstrap span [45.41%, 50.16%] |
| Logit mix | — | 54.93% ± 0.56%<br>Seed [54.24%, 55.62%]<br>Bootstrap span [52.95%, 56.82%] | 57.03% ± 0.43%<br>Seed [56.50%, 57.56%]<br>Bootstrap span [55.26%, 58.82%] | 61.64% ± 0.40%<br>Seed [61.15%, 62.13%]<br>Bootstrap span [59.80%, 63.34%] | 66.98% ± 0.37%<br>Seed [66.52%, 67.44%]<br>Bootstrap span [65.31%, 68.62%] | 72.19% ± 0.24%<br>Seed [71.89%, 72.48%]<br>Bootstrap span [70.81%, 73.70%] |

Source: `outputs/metrics/fewshot/fewshot-test.csv`, `outputs/metrics/fewshot/fewshot-stats-rows.csv`, `outputs/metrics/fewshot/fewshot-stats-summary.csv`, `outputs/metrics/fewshot/fewshot-stats-config.json`, `outputs/metrics/fewshot/cub200/selection/freeze.json`.

<!-- END R24:main-cub200 -->

![Few-shot scaling curves](../docs/reports/figures/fewshot_accuracy_curves.png)

Fitted curves show mean and sample SD; zero-shot is a single fixed reference. The mixture combines zero-shot and the converged probe, not the text-initialized head.

## 4. Initialization comparison

<!-- BEGIN R24:h1 -->

**H1. Text-init vs random-init.** Δ is other − reference. Δ uses top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet (primary metrics in `configs/fewshot/protocol-v1.yaml`). Seed CIs are Student-t intervals. Exact two-sided McNemar tests use paired per-image top-1 correctness, with Holm correction within each dataset. Direction uses the primary-metric Δ. A displayed zero p-value reflects numerical underflow in the source.

| Dataset | Metric | k | Contrast | Mean Δ | Seed 95% CI | Seeds other better | Seeds Holm-significant in favour | Max Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | top-1 accuracy | 1 | Text-init SGD − Random-init SGD | +13.80 pp | [+11.52 pp, +16.08 pp] | 5/5 | 5/5 | 1.50e-264 |
| CIFAR-10 | top-1 accuracy | 2 | Text-init SGD − Random-init SGD | +10.37 pp | [+6.73 pp, +14.00 pp] | 5/5 | 5/5 | 1.25e-151 |
| CIFAR-10 | top-1 accuracy | 4 | Text-init SGD − Random-init SGD | +0.92 pp | [+0.70 pp, +1.14 pp] | 5/5 | 5/5 | 4.79e-11 |
| CIFAR-10 | top-1 accuracy | 8 | Text-init SGD − Random-init SGD | +0.52 pp | [+0.47 pp, +0.58 pp] | 5/5 | 5/5 | 1.09e-05 |
| CIFAR-10 | top-1 accuracy | 16 | Text-init SGD − Random-init SGD | +0.40 pp | [+0.26 pp, +0.54 pp] | 5/5 | 5/5 | 1.17e-02 |
| Oxford-IIIT Pet | mean per-class accuracy | 1 | Text-init SGD − Random-init SGD | +54.19 pp | [+50.64 pp, +57.75 pp] | 5/5 | 5/5 | 0.00e+00 |
| Oxford-IIIT Pet | mean per-class accuracy | 2 | Text-init SGD − Random-init SGD | +10.24 pp | [+9.32 pp, +11.16 pp] | 5/5 | 5/5 | 3.09e-71 |
| Oxford-IIIT Pet | mean per-class accuracy | 4 | Text-init SGD − Random-init SGD | +10.73 pp | [+9.75 pp, +11.71 pp] | 5/5 | 5/5 | 9.03e-69 |
| Oxford-IIIT Pet | mean per-class accuracy | 8 | Text-init SGD − Random-init SGD | +9.38 pp | [+8.51 pp, +10.25 pp] | 5/5 | 5/5 | 1.32e-54 |
| Oxford-IIIT Pet | mean per-class accuracy | 16 | Text-init SGD − Random-init SGD | +8.49 pp | [+6.94 pp, +10.04 pp] | 5/5 | 5/5 | 9.04e-43 |
| CUB-200-2011 | top-1 accuracy | 1 | Text-init SGD − Random-init SGD | +20.46 pp | [+19.15 pp, +21.76 pp] | 5/5 | 5/5 | 1.70e-194 |
| CUB-200-2011 | top-1 accuracy | 2 | Text-init SGD − Random-init SGD | +22.62 pp | [+21.85 pp, +23.38 pp] | 5/5 | 5/5 | 7.88e-216 |
| CUB-200-2011 | top-1 accuracy | 4 | Text-init SGD − Random-init SGD | +9.50 pp | [+8.21 pp, +10.79 pp] | 5/5 | 5/5 | 2.11e-52 |
| CUB-200-2011 | top-1 accuracy | 8 | Text-init SGD − Random-init SGD | +9.41 pp | [+8.16 pp, +10.66 pp] | 5/5 | 5/5 | 3.21e-40 |
| CUB-200-2011 | top-1 accuracy | 16 | Text-init SGD − Random-init SGD | +9.05 pp | [+7.80 pp, +10.30 pp] | 5/5 | 5/5 | 1.14e-38 |

Source: `outputs/metrics/fewshot/fewshot-stats-summary.csv`, `outputs/metrics/fewshot/fewshot-stats-per-seed.csv`, `outputs/metrics/fewshot/fewshot-stats-config.json`.

<!-- END R24:h1 -->

Text initialization exceeds matched random initialization across all 15 dataset–shot cells. This supports an initialization effect within 200 updates, not superiority at convergence or over zero-shot. Text-init remains below Pet zero-shot throughout. On CIFAR-10 at 16 shots its difference from zero-shot is unresolved; on CUB it exceeds zero-shot only at 16 shots (+3.92 pp).

### Validation selection and Pet nonmonotonicity

<!-- BEGIN R24:pet-selection -->

**Pet selected initialization settings and validation MPCA.** Scores are means over five seeds; the pooled objective gives both initialization arms equal weight.

| k | lr | lambda | Updates | Text validation | Random validation | Pooled validation |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.1 | 0.01 | 200 | 73.35% | 22.52% | 47.93% |
| 2 | 1.0 | 0.0 | 200 | 60.02% | 50.91% | 55.47% |

Source: `outputs/metrics/fewshot/oxford_iiit_pet/selection/freeze.json`, `outputs/metrics/fewshot/oxford_iiit_pet/selection/selection.json`.

<!-- END R24:pet-selection -->

Pet text-init test MPCA falls from 74.92% at one shot to 58.41% at two shots while selected settings change. The pooled validation objective can favor improvements to random-init at the expense of text-init. This does not prove that additional labels cause poorer performance. Arm-specific tuning was not evaluated.

## 5. Mixture comparisons

<!-- BEGIN R24:h2 -->

**H2. Mix vs linear probe and zero-shot.** Δ is other − reference. Δ uses top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet (primary metrics in `configs/fewshot/protocol-v1.yaml`). Seed CIs are Student-t intervals. Exact two-sided McNemar tests use paired per-image top-1 correctness, with Holm correction within each dataset. Direction uses the primary-metric Δ. A displayed zero p-value reflects numerical underflow in the source.

| Dataset | Metric | k | Contrast | Mean Δ | Seed 95% CI | Seeds other better | Seeds Holm-significant in favour | Max Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | top-1 accuracy | 1 | Logit mix − Linear probe | +25.12 pp | [+17.09 pp, +33.14 pp] | 5/5 | 5/5 | 0.00e+00 |
| CIFAR-10 | top-1 accuracy | 1 | Logit mix − Zero-shot | +0.40 pp | [-0.07 pp, +0.88 pp] | 5/5 | 1/5 | 1.00e+00 |
| CIFAR-10 | top-1 accuracy | 2 | Logit mix − Linear probe | +14.49 pp | [+9.00 pp, +19.97 pp] | 5/5 | 5/5 | 1.50e-142 |
| CIFAR-10 | top-1 accuracy | 2 | Logit mix − Zero-shot | +0.69 pp | [+0.39 pp, +1.00 pp] | 5/5 | 4/5 | 6.80e-02 |
| CIFAR-10 | top-1 accuracy | 4 | Logit mix − Linear probe | +6.70 pp | [+4.47 pp, +8.94 pp] | 5/5 | 5/5 | 6.68e-44 |
| CIFAR-10 | top-1 accuracy | 4 | Logit mix − Zero-shot | +0.88 pp | [+0.53 pp, +1.23 pp] | 5/5 | 5/5 | 5.87e-03 |
| CIFAR-10 | top-1 accuracy | 8 | Logit mix − Linear probe | +3.38 pp | [+1.93 pp, +4.83 pp] | 5/5 | 5/5 | 1.94e-14 |
| CIFAR-10 | top-1 accuracy | 8 | Logit mix − Zero-shot | +1.47 pp | [+0.97 pp, +1.96 pp] | 5/5 | 5/5 | 3.23e-04 |
| CIFAR-10 | top-1 accuracy | 16 | Logit mix − Linear probe | +1.75 pp | [+0.93 pp, +2.57 pp] | 5/5 | 5/5 | 4.77e-03 |
| CIFAR-10 | top-1 accuracy | 16 | Logit mix − Zero-shot | +1.83 pp | [+1.41 pp, +2.25 pp] | 5/5 | 5/5 | 1.12e-07 |
| Oxford-IIIT Pet | mean per-class accuracy | 1 | Logit mix − Linear probe | +50.84 pp | [+45.69 pp, +55.98 pp] | 5/5 | 5/5 | 0.00e+00 |
| Oxford-IIIT Pet | mean per-class accuracy | 1 | Logit mix − Zero-shot | +0.24 pp | [-0.17 pp, +0.66 pp] | 4/5 | 0/5 | 1.00e+00 |
| Oxford-IIIT Pet | mean per-class accuracy | 2 | Logit mix − Linear probe | +39.34 pp | [+37.30 pp, +41.38 pp] | 5/5 | 5/5 | 0.00e+00 |
| Oxford-IIIT Pet | mean per-class accuracy | 2 | Logit mix − Zero-shot | +0.55 pp | [+0.20 pp, +0.89 pp] | 5/5 | 1/5 | 1.00e+00 |
| Oxford-IIIT Pet | mean per-class accuracy | 4 | Logit mix − Linear probe | +24.90 pp | [+23.52 pp, +26.28 pp] | 5/5 | 5/5 | 1.62e-177 |
| Oxford-IIIT Pet | mean per-class accuracy | 4 | Logit mix − Zero-shot | +1.12 pp | [+0.22 pp, +2.02 pp] | 5/5 | 1/5 | 1.00e+00 |
| Oxford-IIIT Pet | mean per-class accuracy | 8 | Logit mix − Linear probe | +15.87 pp | [+14.76 pp, +16.97 pp] | 5/5 | 5/5 | 5.01e-96 |
| Oxford-IIIT Pet | mean per-class accuracy | 8 | Logit mix − Zero-shot | +1.75 pp | [+1.32 pp, +2.17 pp] | 5/5 | 5/5 | 2.39e-02 |
| Oxford-IIIT Pet | mean per-class accuracy | 16 | Logit mix − Linear probe | +9.72 pp | [+8.83 pp, +10.61 pp] | 5/5 | 5/5 | 6.55e-59 |
| Oxford-IIIT Pet | mean per-class accuracy | 16 | Logit mix − Zero-shot | +2.00 pp | [+1.58 pp, +2.43 pp] | 5/5 | 5/5 | 2.91e-02 |
| CUB-200-2011 | top-1 accuracy | 1 | Logit mix − Linear probe | +27.08 pp | [+25.77 pp, +28.38 pp] | 5/5 | 5/5 | 6.80e-231 |
| CUB-200-2011 | top-1 accuracy | 1 | Logit mix − Zero-shot | +1.87 pp | [+1.18 pp, +2.57 pp] | 5/5 | 5/5 | 3.28e-03 |
| CUB-200-2011 | top-1 accuracy | 2 | Logit mix − Linear probe | +17.69 pp | [+16.41 pp, +18.97 pp] | 5/5 | 5/5 | 8.56e-104 |
| CUB-200-2011 | top-1 accuracy | 2 | Logit mix − Zero-shot | +3.98 pp | [+3.45 pp, +4.51 pp] | 5/5 | 5/5 | 1.10e-16 |
| CUB-200-2011 | top-1 accuracy | 4 | Logit mix − Linear probe | +9.68 pp | [+9.32 pp, +10.04 pp] | 5/5 | 5/5 | 2.04e-47 |
| CUB-200-2011 | top-1 accuracy | 4 | Logit mix − Zero-shot | +8.58 pp | [+8.09 pp, +9.08 pp] | 5/5 | 5/5 | 3.41e-47 |
| CUB-200-2011 | top-1 accuracy | 8 | Logit mix − Linear probe | +4.58 pp | [+4.11 pp, +5.06 pp] | 5/5 | 5/5 | 2.51e-22 |
| CUB-200-2011 | top-1 accuracy | 8 | Logit mix − Zero-shot | +13.93 pp | [+13.47 pp, +14.39 pp] | 5/5 | 5/5 | 3.05e-86 |
| CUB-200-2011 | top-1 accuracy | 16 | Logit mix − Linear probe | +2.43 pp | [+2.22 pp, +2.64 pp] | 5/5 | 5/5 | 2.23e-09 |
| CUB-200-2011 | top-1 accuracy | 16 | Logit mix − Zero-shot | +19.13 pp | [+18.84 pp, +19.42 pp] | 5/5 | 5/5 | 4.73e-162 |

Source: `outputs/metrics/fewshot/fewshot-stats-summary.csv`, `outputs/metrics/fewshot/fewshot-stats-per-seed.csv`, `outputs/metrics/fewshot/fewshot-stats-config.json`.

<!-- END R24:h2 -->

<!-- BEGIN R24:gap -->

**Low-shot gap.** Mean differences from the zero-shot endpoint. Δ uses top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet (primary metrics in `configs/fewshot/protocol-v1.yaml`).

| Dataset | Metric | k | Linear probe − zero-shot | Mix − zero-shot |
| --- | --- | --- | --- | --- |
| CIFAR-10 | top-1 accuracy | 1 | -24.71 pp | +0.40 pp |
| CIFAR-10 | top-1 accuracy | 2 | -13.79 pp | +0.69 pp |
| CIFAR-10 | top-1 accuracy | 4 | -5.83 pp | +0.88 pp |
| CIFAR-10 | top-1 accuracy | 8 | -1.91 pp | +1.47 pp |
| CIFAR-10 | top-1 accuracy | 16 | +0.08 pp | +1.83 pp |
| Oxford-IIIT Pet | mean per-class accuracy | 1 | -50.60 pp | +0.24 pp |
| Oxford-IIIT Pet | mean per-class accuracy | 2 | -38.80 pp | +0.55 pp |
| Oxford-IIIT Pet | mean per-class accuracy | 4 | -23.78 pp | +1.12 pp |
| Oxford-IIIT Pet | mean per-class accuracy | 8 | -14.12 pp | +1.75 pp |
| Oxford-IIIT Pet | mean per-class accuracy | 16 | -7.72 pp | +2.00 pp |
| CUB-200-2011 | top-1 accuracy | 1 | -25.20 pp | +1.87 pp |
| CUB-200-2011 | top-1 accuracy | 2 | -13.71 pp | +3.98 pp |
| CUB-200-2011 | top-1 accuracy | 4 | -1.09 pp | +8.58 pp |
| CUB-200-2011 | top-1 accuracy | 8 | +9.34 pp | +13.93 pp |
| CUB-200-2011 | top-1 accuracy | 16 | +16.70 pp | +19.13 pp |

Source: `outputs/metrics/fewshot/fewshot-stats-summary.csv`.

<!-- END R24:gap -->

<!-- BEGIN R24:verdict -->

**Verdict by dataset and shot count.** Δ uses top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet (primary metrics in `configs/fewshot/protocol-v1.yaml`). Helps requires a seed 95% CI strictly above zero and at least 4/5 Holm-significant seeds with positive Δ. Hurts requires a CI strictly below zero and at least 4/5 Holm-significant seeds with negative Δ. All other cells are classified as no clear effect.

| Dataset | Metric | k | Text-init vs random-init | Mix vs linear probe | Mix vs zero-shot |
| --- | --- | --- | --- | --- | --- |
| CIFAR-10 | top-1 accuracy | 1 | helps | helps | no clear effect |
| CIFAR-10 | top-1 accuracy | 2 | helps | helps | helps |
| CIFAR-10 | top-1 accuracy | 4 | helps | helps | helps |
| CIFAR-10 | top-1 accuracy | 8 | helps | helps | helps |
| CIFAR-10 | top-1 accuracy | 16 | helps | helps | helps |
| Oxford-IIIT Pet | mean per-class accuracy | 1 | helps | helps | no clear effect |
| Oxford-IIIT Pet | mean per-class accuracy | 2 | helps | helps | no clear effect |
| Oxford-IIIT Pet | mean per-class accuracy | 4 | helps | helps | no clear effect |
| Oxford-IIIT Pet | mean per-class accuracy | 8 | helps | helps | helps |
| Oxford-IIIT Pet | mean per-class accuracy | 16 | helps | helps | helps |
| CUB-200-2011 | top-1 accuracy | 1 | helps | helps | helps |
| CUB-200-2011 | top-1 accuracy | 2 | helps | helps | helps |
| CUB-200-2011 | top-1 accuracy | 4 | helps | helps | helps |
| CUB-200-2011 | top-1 accuracy | 8 | helps | helps | helps |
| CUB-200-2011 | top-1 accuracy | 16 | helps | helps | helps |

Source: `outputs/metrics/fewshot/fewshot-stats-summary.csv`, `outputs/metrics/fewshot/fewshot-stats-per-seed.csv`, `outputs/metrics/fewshot/fewshot-stats-config.json`.

<!-- END R24:verdict -->

The mixture improves on the converged probe in all 15 cells. At one shot, much of its gain recovers a weak probe's deficit relative to zero-shot. Against zero-shot, early CIFAR/Pet changes can be inconclusive. At 16 shots, mean gains are +1.83 pp CIFAR-10 top-1, +2.00 pp Pet MPCA and +19.13 pp CUB top-1. These are within-dataset differences.

## 6. Component ablations

<!-- BEGIN R24:ablation -->

**Component ablations.** Δ is ablated − full. Δ uses top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet (primary metrics in `configs/fewshot/protocol-v1.yaml`). The zero-shot prompt comparison has one paired run and no seed CI. The ablation analysis applies Holm within each dataset across the ablation comparisons, with a separate family for the linear-probe control. The main analysis uses the few-shot method comparisons as its family within each dataset.

| Dataset | Metric | Component | Full arm | k | Mean Δ | Seed 95% CI | Runs full better | Runs Holm-significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | top-1 accuracy | `text_initialization` | Text-init SGD | 1 | -13.80 pp | [-16.08 pp, -11.52 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `text_initialization` | Text-init SGD | 2 | -10.37 pp | [-14.00 pp, -6.73 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `text_initialization` | Text-init SGD | 4 | -0.92 pp | [-1.14 pp, -0.70 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `text_initialization` | Text-init SGD | 8 | -0.52 pp | [-0.58 pp, -0.47 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `text_initialization` | Text-init SGD | 16 | -0.40 pp | [-0.54 pp, -0.26 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 1 | -25.12 pp | [-33.14 pp, -17.09 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 2 | -14.49 pp | [-19.97 pp, -9.00 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 4 | -6.70 pp | [-8.94 pp, -4.47 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 8 | -3.38 pp | [-4.83 pp, -1.93 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 16 | -1.75 pp | [-2.57 pp, -0.93 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 1 | -0.40 pp | [-0.88 pp, +0.07 pp] | 5/5 | 1/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 2 | -0.69 pp | [-1.00 pp, -0.39 pp] | 5/5 | 4/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 4 | -0.88 pp | [-1.23 pp, -0.53 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 8 | -1.47 pp | [-1.96 pp, -0.97 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 16 | -1.83 pp | [-2.25 pp, -1.41 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `alpha_selection` | Logit mix | 1 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `alpha_selection` | Logit mix | 2 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `alpha_selection` | Logit mix | 4 | -0.29 pp | [-0.71 pp, +0.13 pp] | 3/5 | 2/5 |
| CIFAR-10 | top-1 accuracy | `alpha_selection` | Logit mix | 8 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `alpha_selection` | Logit mix | 16 | -0.16 pp | [-0.57 pp, +0.24 pp] | 4/5 | 1/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Zero-shot | 0 | -1.49 pp | — | 1/1 | 1/1 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Text-init SGD | 1 | -0.46 pp | [-0.83 pp, -0.09 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Text-init SGD | 2 | +0.28 pp | [-0.01 pp, +0.57 pp] | 0/5 | 1/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Text-init SGD | 4 | -0.08 pp | [-0.14 pp, -0.02 pp] | 4/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Text-init SGD | 8 | -0.01 pp | [-0.03 pp, +0.00 pp] | 4/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Text-init SGD | 16 | -0.04 pp | [-0.06 pp, -0.01 pp] | 5/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Logit mix | 1 | -1.19 pp | [-1.33 pp, -1.05 pp] | 5/5 | 5/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Logit mix | 2 | -1.19 pp | [-2.27 pp, -0.11 pp] | 5/5 | 4/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Logit mix | 4 | -0.78 pp | [-1.40 pp, -0.16 pp] | 5/5 | 3/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Logit mix | 8 | -0.50 pp | [-0.67 pp, -0.33 pp] | 5/5 | 4/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt` | Logit mix | 16 | -0.22 pp | [-0.44 pp, +0.00 pp] | 4/5 | 1/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt_control` | Linear probe | 1 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt_control` | Linear probe | 2 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt_control` | Linear probe | 4 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt_control` | Linear probe | 8 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CIFAR-10 | top-1 accuracy | `starting_prompt_control` | Linear probe | 16 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `text_initialization` | Text-init SGD | 1 | -54.19 pp | [-57.75 pp, -50.64 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `text_initialization` | Text-init SGD | 2 | -10.24 pp | [-11.16 pp, -9.32 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `text_initialization` | Text-init SGD | 4 | -10.73 pp | [-11.71 pp, -9.75 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `text_initialization` | Text-init SGD | 8 | -9.38 pp | [-10.25 pp, -8.51 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `text_initialization` | Text-init SGD | 16 | -8.49 pp | [-10.04 pp, -6.94 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_few_shot_only` | Logit mix | 1 | -50.84 pp | [-55.98 pp, -45.69 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_few_shot_only` | Logit mix | 2 | -39.34 pp | [-41.38 pp, -37.30 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_few_shot_only` | Logit mix | 4 | -24.90 pp | [-26.28 pp, -23.52 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_few_shot_only` | Logit mix | 8 | -15.87 pp | [-16.97 pp, -14.76 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_few_shot_only` | Logit mix | 16 | -9.72 pp | [-10.61 pp, -8.83 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_zero_shot_only` | Logit mix | 1 | -0.24 pp | [-0.66 pp, +0.17 pp] | 4/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_zero_shot_only` | Logit mix | 2 | -0.55 pp | [-0.89 pp, -0.20 pp] | 5/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_zero_shot_only` | Logit mix | 4 | -1.12 pp | [-2.02 pp, -0.22 pp] | 5/5 | 1/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_zero_shot_only` | Logit mix | 8 | -1.75 pp | [-2.17 pp, -1.32 pp] | 5/5 | 4/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `mixing_to_zero_shot_only` | Logit mix | 16 | -2.00 pp | [-2.43 pp, -1.58 pp] | 5/5 | 4/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `alpha_selection` | Logit mix | 1 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `alpha_selection` | Logit mix | 2 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `alpha_selection` | Logit mix | 4 | -1.76 pp | [-2.31 pp, -1.21 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `alpha_selection` | Logit mix | 8 | -1.50 pp | [-2.02 pp, -0.99 pp] | 5/5 | 4/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `alpha_selection` | Logit mix | 16 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Zero-shot | 0 | -3.42 pp | — | 1/1 | 1/1 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Text-init SGD | 1 | -18.46 pp | [-21.54 pp, -15.38 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Text-init SGD | 2 | -0.30 pp | [-0.61 pp, +0.02 pp] | 4/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Text-init SGD | 4 | -0.50 pp | [-0.87 pp, -0.13 pp] | 5/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Text-init SGD | 8 | -0.35 pp | [-0.72 pp, +0.03 pp] | 5/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Text-init SGD | 16 | -0.31 pp | [-0.71 pp, +0.09 pp] | 5/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Logit mix | 1 | -3.47 pp | [-4.21 pp, -2.74 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Logit mix | 2 | -3.36 pp | [-3.95 pp, -2.78 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Logit mix | 4 | -3.50 pp | [-4.17 pp, -2.84 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Logit mix | 8 | -4.51 pp | [-5.36 pp, -3.66 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt` | Logit mix | 16 | -3.61 pp | [-4.38 pp, -2.85 pp] | 5/5 | 5/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt_control` | Linear probe | 1 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt_control` | Linear probe | 2 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt_control` | Linear probe | 4 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt_control` | Linear probe | 8 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| Oxford-IIIT Pet | mean per-class accuracy | `starting_prompt_control` | Linear probe | 16 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `text_initialization` | Text-init SGD | 1 | -20.46 pp | [-21.76 pp, -19.15 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `text_initialization` | Text-init SGD | 2 | -22.62 pp | [-23.38 pp, -21.85 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `text_initialization` | Text-init SGD | 4 | -9.50 pp | [-10.79 pp, -8.21 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `text_initialization` | Text-init SGD | 8 | -9.41 pp | [-10.66 pp, -8.16 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `text_initialization` | Text-init SGD | 16 | -9.05 pp | [-10.30 pp, -7.80 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 1 | -27.08 pp | [-28.38 pp, -25.77 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 2 | -17.69 pp | [-18.97 pp, -16.41 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 4 | -9.68 pp | [-10.04 pp, -9.32 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 8 | -4.58 pp | [-5.06 pp, -4.11 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_few_shot_only` | Logit mix | 16 | -2.43 pp | [-2.64 pp, -2.22 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 1 | -1.87 pp | [-2.57 pp, -1.18 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 2 | -3.98 pp | [-4.51 pp, -3.45 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 4 | -8.58 pp | [-9.08 pp, -8.09 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 8 | -13.93 pp | [-14.39 pp, -13.47 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `mixing_to_zero_shot_only` | Logit mix | 16 | -19.13 pp | [-19.42 pp, -18.84 pp] | 5/5 | 5/5 |
| CUB-200-2011 | top-1 accuracy | `alpha_selection` | Logit mix | 1 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `alpha_selection` | Logit mix | 2 | +0.22 pp | [-0.40 pp, +0.83 pp] | 1/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `alpha_selection` | Logit mix | 4 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `alpha_selection` | Logit mix | 8 | -1.23 pp | [-1.85 pp, -0.60 pp] | 5/5 | 2/5 |
| CUB-200-2011 | top-1 accuracy | `alpha_selection` | Logit mix | 16 | -0.92 pp | [-1.07 pp, -0.76 pp] | 5/5 | 2/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Zero-shot | 0 | -1.28 pp | — | 1/1 | 0/1 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Text-init SGD | 1 | -0.00 pp | [-0.18 pp, +0.17 pp] | 3/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Text-init SGD | 2 | +0.02 pp | [-0.30 pp, +0.33 pp] | 2/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Text-init SGD | 4 | -0.18 pp | [-0.64 pp, +0.28 pp] | 3/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Text-init SGD | 8 | -0.25 pp | [-0.61 pp, +0.12 pp] | 3/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Text-init SGD | 16 | -0.24 pp | [-0.54 pp, +0.07 pp] | 4/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Logit mix | 1 | -1.38 pp | [-2.18 pp, -0.58 pp] | 5/5 | 2/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Logit mix | 2 | -0.55 pp | [-1.26 pp, +0.16 pp] | 4/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Logit mix | 4 | -1.16 pp | [-1.55 pp, -0.76 pp] | 5/5 | 2/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Logit mix | 8 | -0.75 pp | [-1.10 pp, -0.39 pp] | 5/5 | 3/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt` | Logit mix | 16 | -0.46 pp | [-0.73 pp, -0.19 pp] | 5/5 | 1/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt_control` | Linear probe | 1 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt_control` | Linear probe | 2 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt_control` | Linear probe | 4 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt_control` | Linear probe | 8 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |
| CUB-200-2011 | top-1 accuracy | `starting_prompt_control` | Linear probe | 16 | +0.00 pp | [+0.00 pp, +0.00 pp] | 0/5 | 0/5 |

Source: `outputs/metrics/ablation/ablation-summary.csv`, `outputs/metrics/ablation/ablation-config.json`.

<!-- END R24:ablation -->

Both score sources contribute to the mixture's recovery. Fixing alpha at 0.5 can reproduce full results exactly when the original setting was already 0.5. On Pet at four shots, this restriction lowers mean MPCA by 1.76 pp (seed interval [-2.31, -1.21] pp; five Holm-significant seeds). Generic-prompt ablations reselect hyperparameters and measure wording plus selection sensitivity. CUB's starting prompt is already a single template. See the [ablation design](r21-ablation.md).

## 7. Paired error analysis

The verified CUB comparison uses 16 shots and support seed 0. Reconstructed paired predictions show 111 classes with improved recall, 52 unchanged and 37 degraded. Whip-poor-will recall falls from 78.95% to 26.32%, illustrating species-level losses despite an aggregate gain. One seed does not establish persistent class-level effects.

![Paired confusion matrices](../docs/reports/figures/cub200_confusion_comparison.png)

<!-- BEGIN R24:r20-examples -->

**Paired main-grid examples.** CUB-200-2011, k=16, support seed 0. First IDs in lexical order within six recovered, five regressed and five jointly wrong cases; this is a descriptive sample, not a prevalence estimate. Ground truth and both predictions are verified from paired sidecars. The IEEE report includes the corresponding original-image panels and source hashes. No causal visual annotation is inferred from prediction records.

| Outcome | Sample ID | Truth | Linear probe | Mix |
| --- | --- | --- | --- | --- |
| recovered | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0024_796089 | Black footed Albatross | Pomarine Jaeger | Black footed Albatross |
| recovered | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0033_796086 | Black footed Albatross | Sooty Albatross | Black footed Albatross |
| recovered | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0037_796120 | Black footed Albatross | Pomarine Jaeger | Black footed Albatross |
| recovered | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0045_796129 | Black footed Albatross | Sooty Albatross | Black footed Albatross |
| recovered | cub200:002.Laysan_Albatross/Laysan_Albatross_0012_696 | Laysan Albatross | Black footed Albatross | Laysan Albatross |
| recovered | cub200:002.Laysan_Albatross/Laysan_Albatross_0042_801 | Laysan Albatross | White Pelican | Laysan Albatross |
| regressed | cub200:009.Brewer_Blackbird/Brewer_Blackbird_0099_2560 | Brewer Blackbird | Brewer Blackbird | Boat tailed Grackle |
| regressed | cub200:020.Yellow_breasted_Chat/Yellow_Breasted_Chat_0072_21830 | Yellow breasted Chat | Yellow breasted Chat | Blue winged Warbler |
| regressed | cub200:022.Chuck_will_Widow/Chuck_Will_Widow_0033_22792 | Chuck will Widow | Chuck will Widow | Nighthawk |
| regressed | cub200:022.Chuck_will_Widow/Chuck_Will_Widow_0045_22798 | Chuck will Widow | Chuck will Widow | Nighthawk |
| regressed | cub200:025.Pelagic_Cormorant/Pelagic_Cormorant_0014_23801 | Pelagic Cormorant | Pelagic Cormorant | Brandt Cormorant |
| both_wrong | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0008_796083 | Black footed Albatross | Pomarine Jaeger | Pomarine Jaeger |
| both_wrong | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0025_796057 | Black footed Albatross | Sooty Albatross | Sooty Albatross |
| both_wrong | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0049_796063 | Black footed Albatross | Heermann Gull | Heermann Gull |
| both_wrong | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0064_796101 | Black footed Albatross | Pomarine Jaeger | Pomarine Jaeger |
| both_wrong | cub200:001.Black_footed_Albatross/Black_Footed_Albatross_0078_796126 | Black footed Albatross | Sooty Albatross | Sooty Albatross |

Source: `outputs/metrics/publication/cub200-examples.json`.

<!-- END R24:r20-examples -->

![Verified examples 1–8](../docs/reports/figures/cub200_verified_examples_a.png)

![Verified examples 9–16](../docs/reports/figures/cub200_verified_examples_b.png)

These examples are selected by outcome and lexical ID, not sampled to estimate prevalence. Original-image hashes and held-out membership are documented in [figure provenance](../docs/reports/figure-provenance.json). Background, pose and patch-resolution explanations remain untested hypotheses.

### Historical exploratory comparison

The following seed-42 tables are retained as a historical diagnostic, separate from the verified seed-0 analysis. Complete prediction sidecars for this earlier draw are unavailable, so its species changes cannot be independently reconstructed. They are not substituted for main-grid results or used as verified image evidence.

<!-- BEGIN R24:r23 -->

**Historical exploratory CUB species outcomes.** Per-species top-1 accuracy (per-class recall) on CUB-200-2011 at k = 16 on a separate seed-42 draw. Mix relative to the linear probe.

| Outcome | Species | Share |
| --- | --- | --- |
| Improved | 118 | 59.00% |
| Unchanged | 47 | 23.50% |
| Degraded | 35 | 17.50% |

Source: `outputs/metrics/cub200/per_class_comparison_200.csv`.

**Historical exploratory species gains and losses.** Per-species top-1 accuracy (per-class recall) on CUB-200-2011 at k = 16 on a separate seed-42 draw.

| Group | Species | Test count | Linear probe | Mix | Δ |
| --- | --- | --- | --- | --- | --- |
| Gain | Northern Fulmar | 30 | 46.67% | 76.67% | +30.00 pp |
| Gain | American Three toed Woodpecker | 20 | 75.00% | 95.00% | +20.00 pp |
| Gain | Acadian Flycatcher | 29 | 34.48% | 51.72% | +17.24 pp |
| Gain | Black Tern | 30 | 60.00% | 76.67% | +16.67 pp |
| Gain | Pigeon Guillemot | 28 | 67.86% | 82.14% | +14.29 pp |
| Loss | Red cockaded Woodpecker | 29 | 89.66% | 58.62% | -31.03 pp |
| Loss | Whip poor Will | 19 | 68.42% | 42.11% | -26.32 pp |
| Loss | Geococcyx | 30 | 90.00% | 73.33% | -16.67 pp |
| Loss | Bewick Wren | 30 | 63.33% | 46.67% | -16.67 pp |
| Loss | Sayornis | 30 | 66.67% | 50.00% | -16.67 pp |

Source: `outputs/metrics/cub200/per_class_comparison_200.csv`.

<!-- END R24:r23 -->

## 8. Reproduction and demonstration

The official released CIFAR-10 recipe obtains 89.83%, compared with 89.82% for the project pipeline and 91.3% in the paper. Tested weight/preprocessing changes account for at most 0.01 pp; the remaining gap is unresolved. Pet's paper-release project score is 87.25% MPCA versus the published 87.0%, representing numerical agreement rather than formal equivalence. See the [controlled reproduction](r05-openai-reproduction.md) and [earlier prompt-selection protocol](research-protocol.md).

The Gradio demonstration performs zero-shot classification and training-gallery retrieval. It does not deploy the evaluated few-shot heads, establish application accuracy or provide calibrated probabilities.

## 9. Limitations and reproducibility

The study uses one frozen backbone and one validation split per dataset. Repeated grid selection, small class populations and shared test data limit generalization. Future work should preregister alternative splits and optimization budgets, and test whether class-level gains and losses recur.

Recorded main runs used clean revision `766303f` on Kaggle with Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0, NumPy 2.1.3, scikit-learn 1.6.1 and sentence-transformers 5.7.0. Ablations used revision `ed4d2e6` and retain their own environment records. The supported local installation is Python 3.11 with `uv.lock`; it should not be described as the identical historical Kaggle environment.

Use the [README](../README.md) for installation, saved-artifact checks and model reruns. [Local verification evidence](../outputs/metrics/publication/local-reproduction.json) and [Colab verification evidence](../outputs/metrics/publication/colab-reproduction.json) document prior isolated checks of saved results. These records do not establish a fresh full model rerun or certify later source changes.
