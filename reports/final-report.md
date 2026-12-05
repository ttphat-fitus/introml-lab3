# Lab 03 — CLIP prompt research and local demo

## 1. Paper information

- **Title:** Learning Transferable Visual Models From Natural Language Supervision
- **Authors:** Alec Radford et al.
- **arXiv:** 2103.00020, first submitted 26 February 2021
- **Venue/date:** ICML 2021, PMLR 139:8748–8763
- **Rank:** CORE/ICORE A* (checked 8 November 2026)
- **Primary source:** [PMLR paper](https://proceedings.mlr.press/v139/radford21a.html)
- **Detailed review:** [paper-review.md](paper-review.md)

## 2. Problem and learning setting

Conventional image classifiers need a fixed output class list and labeled task data. CLIP learns a shared representation for images and natural-language text from paired image-caption data, then transfers to classification by comparing an image embedding with text descriptions of candidate classes. Its original learning setting is large-scale contrastive image-text pretraining; downstream zero-shot classification does not train a new classifier for each dataset.

This project first studies manual prompt wording and then few-shot classifier adaptation on frozen image/text encoders. The few-shot study compares a converged linear probe, matched text/random initialization under 200 SGD updates, and zero-shot/probe logit mixing on three datasets. The primary research hypotheses are whether text initialization improves the matched finite-budget control (H1), and whether mixing closes the low-shot gap relative to a probe and zero-shot (H2). No CLIP encoder parameters are trained. The earlier prompt study changes prompt wording while keeping all model weights frozen. Because labeled validation data selects the prompt strategy, the method is described as **validation-selected zero-shot inference**, not dataset-free adaptation.

## 3. Paper method and related work

CLIP has an image encoder and a text encoder. During pretraining, matched image-caption embeddings are brought together and mismatched pairs in the batch are separated with a symmetric contrastive objective. At inference, class names are inserted into prompt templates; normalized text embeddings are compared with normalized image embeddings using cosine similarity. Multiple templates can be combined into one class representation.

CoOp replaces hand-written context with learned continuous prompt tokens. CoCoOp adds an image-conditioned context network to improve transfer to unseen classes. Both train prompt parameters; this project instead keeps CLIP frozen and compares a small preregistered set of manual templates. See [paper-review.md](paper-review.md) for the related-work notes and citations.

## 4. Datasets and protocol

| Dataset | Source/split | Classes | Validation protocol | Terms |
|---|---|---:|---|---|
| CIFAR-10 | Official train/test partitions | 10 | Stratified 10% of official train, seed 42; official test untouched | Follow [dataset guidance](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Oxford-IIIT Pet | Official trainval/test partitions | 37 | Stratified 10% of official trainval, seed 42; test reserved for final evaluation | CC BY-SA 4.0; image copyright remains with original owners |
| CUB-200-2011 | Official train/test membership | 200 | Stratified 10% of train, seed 42 (600 validation images); test 5,794 images | Follow the CaltechDATA source and original image-owner terms |

The model was `sentence-transformers/clip-ViT-B-32`, revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`. The paper-release prompt templates are pinned to OpenAI/CLIP revision `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. Prompt candidates and selection rules were fixed before evaluation. Top-1 validation accuracy selected the strategy, with macro-F1 as tie-breaker. Both choices were frozen before opening either official test split. Full sign-off and selection records are in [research-protocol.md](research-protocol.md).

The Oxford source archives used for the run matched the official Torchvision MD5 metadata: images `5c4f3ee8e5d25df40f4fd59a7f44e54c`; annotations `95a8c909bbe2e81eed6a22bccdf3f68f`. The slow Oxford endpoint required an Academic Torrents transport mirror; the archives were checksum-verified before use. Dataset files are local and are not committed.

## 5. Earlier prompt hypothesis and validation selections

**Hypothesis:** task-aware manual prompts and their embedding ensemble may improve over the paper-release prompt baseline, with different effects on general-object CIFAR-10 and fine-grained Oxford-IIIT Pet.

| Dataset | Validation count | Baseline top-1 / macro-F1 | Selected candidate | Selected top-1 / macro-F1 |
|---|---:|---:|---|---:|
| CIFAR-10 | 5,000 | 89.90% / 89.89% | `thumbnail` | 89.66% / 89.65% |
| Oxford-IIIT Pet | 368 | 84.78% / 84.31% | `task_aware_ensemble` | 86.41% / 86.13% |

These validation results document prompt selection only; final performance is measured on the separate official test splits below.

## 6. Prompt-study final test results

| Dataset | Strategy | Top-1 accuracy | Mean per-class accuracy | Macro-F1 | Δ top-1 vs baseline | Δ MPCA vs baseline | Δ macro-F1 vs baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 (10,000 test images) | Paper-release prompt baseline | 89.82% | 89.82% | 89.80% | — | — | — |
| CIFAR-10 | Validation-selected `thumbnail` | 89.67% | 89.67% | 89.65% | −0.15 pp | −0.15 pp | −0.15 pp |
| Oxford-IIIT Pet (3,669 test images) | Paper-release prompt baseline | 87.54% | 87.25% | 86.84% | — | — | — |
| Oxford-IIIT Pet | Validation-selected `task_aware_ensemble` | 88.42% | 88.22% | 88.12% | +0.87 pp | +0.97 pp | +1.28 pp |

The hypothesis was **partly supported**: the selected prompt ensemble improved all three metrics on Oxford-IIIT Pet (+0.87 pp top-1, +0.97 pp mean per-class accuracy, and +1.28 pp macro-F1), while the selected CIFAR-10 prompt did not improve over the baseline. We retained both outcomes as selected on validation and did not revise prompts based on test performance.

### External paper references

The CLIP paper’s zero-shot table (arXiv Table 11; Table 4 of the PMLR supplementary material) reports 91.3% top-1 for ViT-B/32 on CIFAR-10 and 87.0% mean per-class accuracy on Oxford-IIIT Pet. These are the reference values for this project’s zero-shot runs. To align metric definitions with the paper, `src/clip_lab/metrics.py` computes mean per-class accuracy ($\frac{1}{C}\sum_{c=1}^{C} \text{TP}_c / N_c$, verified against unweighted per-class recall).

| Dataset | Paper metric | Paper zero-shot (Table 11) | Project baseline | Δ vs paper | Project selected | Δ vs paper |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | top-1 accuracy | 91.3% | 89.82% | −1.48 pp | 89.67% (`thumbnail`) | −1.63 pp |
| Oxford-IIIT Pet | mean per-class accuracy | 87.0% | 87.25% | +0.25 pp | 88.22% (`task_aware_ensemble`) | +1.22 pp |

The CIFAR-10 baseline is therefore about 1.5 points below the paper, while the Oxford-IIIT Pet baseline is within a few tenths of a point. The subsequent R05 controlled reproduction found 89.83% with the public OpenAI pipeline and 89.82% with the project pipeline on the same CIFAR-10 test set. The 1.47 pp gap to the paper persisted with the public OpenAI release; the tested checkpoint/preprocessing differences did not explain it. The paper values remain external references. See [R05 reproduction](r05-openai-reproduction.md). The paper’s 95.1% CIFAR-10 figure is a linear probe result (Table 10: logistic regression trained on the full labeled training set) and is not a valid reference for zero-shot results. See [paper-reference-results.csv](paper-reference-results.csv).

### Error observations

- CIFAR-10’s largest selected-run confusion was deer predicted as horse (117 images); cat/dog confusions were also frequent. This is consistent with visually similar classes remaining difficult under zero-shot prompts.
- Oxford-IIIT Pet errors remained concentrated among visually similar cat breeds; the selected run most often confused Birman with Ragdoll (46 images) and British Shorthair with Russian Blue (33 images).
- Full per-class precision/recall/F1 and confusion matrices are in the final test JSONs and [per-class-comparison.csv](../outputs/metrics/per-class-comparison.csv).
- The few-shot CUB-200-2011 species comparisons and error figures are in [Section 7.8](#78-error-analysis-r23).

## 7. Few-shot results and discussion

### 7.1 Setup summary

The few-shot study used frozen, L2-normalized projected CLIP ViT-B/32 features on CIFAR-10, Oxford-IIIT Pet, and CUB-200-2011. The main tables in Section 7.2 give the design as well as the results. Each few-shot arm used k = 1, 2, 4, 8, or 16 labeled examples per class and shared the same support draw with the other arms for each of the 5 sampling seeds. The validation split seed was 42. The primary metric was top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet.

The zero-shot reference scores images against the frozen prompt embeddings. The reference few-shot baseline is an L2-regularized logistic-regression probe. The initialization comparison fits the same linear head by SGD from either the text embeddings or seeded random weights, with the same update budget and shared learning rate and regularization. Logit mix computes `(1 − α) · β · cosine + α · probe logits`, where α controls the weight on the probe and β scales the zero-shot score. The few-shot study selected α, β, and all other fitted-arm hyperparameters on validation only, then froze them before test evaluation. [Few-shot protocol](fewshot-protocol.md)

### 7.2 Main results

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

![Frozen CLIP few-shot primary metric curves](../outputs/figures/fewshot_accuracy_curves.png)

R22 source: PR #39, merged at `958996b`, with publication-label corrections in this change. Each fitted arm is mean ± sample SD across support seeds 0–4; zero-shot is one fixed reference at k=0, not five independent trials. The mixture combines zero-shot and the converged linear probe. Pet uses MPCA; CIFAR-10 and CUB use top-1. Panel scores are not directly comparable across datasets. Inputs: `outputs/metrics/fewshot/fewshot-test.csv`; regenerate with `python -m clip_lab.fewshot_reporting`.

### 7.3 H1 (text vs random init)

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

H1 was preregistered only for k = 1, 2, and 4. The results at k = 8 and 16 complete the curve descriptively. All 15 dataset × k cells had seed 95% confidence intervals entirely above zero and Holm-significant paired McNemar results in favour of text-init in 5/5 seeds. The largest Holm-adjusted McNemar p-value was 1.17e-02 on CIFAR-10 at k = 16. On CIFAR-10, the mean gains were +13.80 pp at k = 1 and +10.37 pp at k = 2. At k = 4, 8, and 16, the gains were statistically significant and practically small, at +0.92 pp, +0.52 pp, and +0.40 pp, respectively. On Pet and CUB-200-2011, the gains remained several percentage points through k = 16, where they were +8.49 pp and +9.05 pp, respectively. On Pet, Δ and its seed interval use mean per-class accuracy. McNemar uses paired per-image top-1 correctness. The conclusion applies to the fixed finite SGD budget, with the same number of updates, learning rate, and regularization for both initializations. The effect on converged fits remains undetermined. The zero-shot comparisons use top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Pet (`outputs/metrics/fewshot/fewshot-stats-summary.csv`, with per-seed Holm tests in `outputs/metrics/fewshot/fewshot-stats-per-seed.csv`). On CIFAR-10 (89.82% zero-shot), text-init SGD was lower in the mean at every k (−13.12 pp at k = 1 to −0.58 pp at k = 16), with seed CIs below zero and Holm significance in 5/5 seeds at k = 1, 2, 4, and 8, and no clear difference at k = 16 (seed CI [−1.30, +0.13] pp, 1/5 seeds significant). On Pet (88.22% zero-shot), text-init SGD was lower at every k with Holm significance in 5/5 seeds, with gaps of −13.30 pp at k = 1, −29.81 pp at k = 2 (the largest deficit), and −9.58 pp at k = 16. On CUB-200-2011 (53.05% zero-shot), text-init SGD was below zero-shot at k = 1, 2, and 4 (−10.71, −4.40, and −4.85 pp, respectively, with 5/5 seeds significant), showed no clear difference at k = 8 (+0.62 pp, seed CI [−0.22, +1.45] pp, 0/5 seeds significant), and significantly exceeded zero-shot only at k = 16 (+3.92 pp, seed CI [+3.08, +4.75] pp, 5/5 seeds significant), the only such result across the three datasets.

<!-- BEGIN R24:pet-selection -->

**Pet selected initialization settings and validation MPCA.** Scores are means over five seeds; the pooled objective gives both initialization arms equal weight.

| k | lr | lambda | Updates | Text validation | Random validation | Pooled validation |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.1 | 0.01 | 200 | 73.35% | 22.52% | 47.93% |
| 2 | 1.0 | 0.0 | 200 | 60.02% | 50.91% | 55.47% |

Source: `outputs/metrics/fewshot/oxford_iiit_pet/selection/freeze.json`, `outputs/metrics/fewshot/oxford_iiit_pet/selection/selection.json`.

<!-- END R24:pet-selection -->

Pet text-init test MPCA fell from 74.92% ± 1.90% at k=1 to 58.41% ± 1.40% at k=2. The selected optimization setting changed at the same time: the learning rate increased tenfold and the L2 penalty was removed, while the 200-update budget stayed fixed. Selection maximized the mean validation score across both initialization arms and all five seeds. It did not maximize text-init alone. At k=2, a candidate with lr=0.01 and lambda=0.1 retained 86.00% text-init validation MPCA but only 2.92% random-init MPCA (44.46% pooled). The selected lr=1.0, lambda=0 setting traded these for 60.02% text-init and 50.91% random-init (55.47% pooled). This explains why the declared selection rule can prefer a setting with lower text-init performance. It is consistent with sensitivity to validation-selected optimization under a finite budget, rather than evidence that additional labeled examples intrinsically reduce accuracy. Isolating the cause would require a preregistered fixed-setting comparison across k; we did not select a replacement using the test results.


### 7.4 Mix vs baseline and the low-shot gap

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

At k = 1 and 2, the probe fell below zero-shot on every dataset. The Low-shot gap table shows that mix closed the deficit in the mean on all three datasets. On Pet at k = 1, the probe was -50.60 pp relative to zero-shot and mix was +0.24 pp relative to zero-shot. The corresponding gain over the probe was +50.84 pp in the H2 table. The large gain over the probe mostly reflects recovery of zero-shot performance on Pet at that shot count. Every validation-selected mixture retained both score sources. [R20 run settings](../outputs/metrics/fewshot/fewshot-test.csv)

The H2 table shows that the advantage over the probe shrank with k on all three datasets. It remained significant in every seed after Holm correction, with a positive seed interval through k = 16. Against zero-shot, the k = 1 intervals crossed zero on CIFAR-10 and Pet. The Pet gain at k = 1 was non-significant in every seed, and at k = 2 and 4 its positive seed intervals were accompanied by only 1/5 seeds with a significant paired result in favour. On CIFAR-10 at k = 1 only 1/5 seeds reached significance in favour, rising to 4/5 at k = 2. On CUB-200-2011, mix exceeded zero-shot with positive seed intervals and significant paired results in every seed at both low shot counts.

### 7.5 Where the improvement helps / does not matter / hurts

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

The Verdict table classifies text-init vs random-init and mix vs linear probe as **helps** at every tested k on each dataset, with a mean gain below 1 pp for text-init vs random-init on CIFAR-10 at k ≥ 4. For mix vs zero-shot, CIFAR-10 shows **no clear effect** at k = 1 and **helps** at k = 2, 4, 8, and 16. Pet shows **no clear effect** at k = 1, 2, and 4 and **helps** at k = 8 and 16. On CUB-200-2011, mix **helps** against zero-shot at every tested k. No dataset-level contrast met the **hurts** rule. The species results in Section 7.8 show where the aggregate CUB gain coexists with local regressions.

### 7.6 Theoretical explanation

The CLIP paper describes a drop when moving from zero-shot to a linear probe trained with very few labels. A small support set can give a probe unstable estimates of class boundaries, especially when the sampled images omit common appearances. CLIP’s text embeddings already define class directions in the same space as the image embeddings. Starting SGD from these directions carries semantic information into the head during the finite training budget. Keeping a fixed contribution from text scores in logit mix can also damp variation in the fitted probe across support draws. The smaller low-shot SDs for mix in the main tables are consistent with this variance-reduction account. [Research protocol](research-protocol.md#question-and-hypothesis), [few-shot protocol](fewshot-protocol.md#question-and-hypotheses), [CLIP paper limitations](paper-review.md#limitations)

The same prior can bias predictions when class wording or the frozen representation misses the relevant visual cues. A sufficiently converged fit of the shared convex SGD objective can erase the effect of the starting weights. The interpretation of H1 therefore depends on the optimization budget, and the interpretation of H2 depends on the validation-selected balance between the text scores and the fitted probe.

Zero-shot accuracy was 53.05% top-1 on CUB-200-2011, 89.82% top-1 on CIFAR-10, and 88.22% mean per-class accuracy on Pet. At k = 16, the mix gain over zero-shot reached +19.13 pp on CUB, compared with +1.83 pp on CIFAR-10 and +2.00 pp on Pet. The linear probe alone overtook zero-shot on CUB at k = 8 (+9.34 pp, after −1.09 pp at k = 4) and on CIFAR-10 only at k = 16 (+0.08 pp). On Pet, the probe was below zero-shot throughout the tested range (−7.72 pp at k = 16). These gaps come from the Low-shot gap table in Section 7.4 and `outputs/metrics/fewshot/fewshot-stats-summary.csv`. The pattern suggests that a few labeled examples can supply information missing from a weak zero-shot prior. Fine-grained bird species names may be rarer and less visually descriptive in web text. With stronger priors on CIFAR-10 and Pet, the slower catch-up of the probe and the smaller mix gains are consistent with small support sets adding mostly sampling noise. No experiment directly tested this explanation by manipulating prior strength, and the cross-dataset comparison is qualitative (Section 7.9). Radford et al. report that zero-shot CLIP “matches the performance of 4-shot logistic regression on the same feature space” on average over the 20 datasets with at least 16 examples per class. [CLIP paper, Section 3.1.5, p. 9 and Figure 6](https://arxiv.org/pdf/2103.00020#page=9) In our results, the crossing is between k = 4 and 8 on CUB and at k = 16 on CIFAR-10, while on Pet it would require more than 16 shots if it occurs. This variation in equivalent shot count is consistent with differences in prior strength. Radford et al. propose using “CLIP’s zero-shot classifier as a prior for the weights of the few-shot classifier” and report that tuning an L2 penalty toward the generated weights often recovered the zero-shot classifier itself. [CLIP paper, Section 3.1.5, p. 9](https://arxiv.org/pdf/2103.00020#page=9) Our text-init SGD uses the zero-shot weights only as a starting point under a fixed SGD budget. Logit mix uses an explicit validation-selected α. Every selected α fell in the interior range 0.25–0.75, so validation retained a contribution from both models (`outputs/metrics/fewshot/fewshot-test.csv` settings and Section 7.4).

### 7.7 Ablation (R21)

<!-- BEGIN R24:ablation -->

**R21 ablation.** Δ is ablated − full. Δ uses top-1 accuracy for CIFAR-10 and CUB-200-2011 and mean per-class accuracy for Oxford-IIIT Pet (primary metrics in `configs/fewshot/protocol-v1.yaml`). The zero-shot prompt comparison has one paired run and no seed CI. R21 applies Holm within each dataset across the ablation comparisons, with a separate family for the linear-probe control. R19 uses the few-shot method comparisons as its family within each dataset.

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

Replacing text initialization with random initialization under the same SGD settings lowered the mean in every R21 text-initialization row, with negative seed intervals and Holm-significant results in favour of the full arm across seeds. Reducing mix to the few-shot endpoint removed the zero-shot contribution and consistently lowered the mean. Reducing it to zero-shot removed the learned contribution and also lowered the mean, with weaker paired evidence on early CIFAR-10 and Pet rows. The two endpoint ablations show that keeping the text contribution accounts for most of the low-shot recovery, while the probe contribution gives additional gains whose strength depends on the dataset and k. [R21 ablation design](r21-ablation.md#setup)

The α ablation fixes the mixture at the midpoint while continuing to select β on validation. Where this reproduces the full settings, the score is unchanged. The R21 table shows a -1.76 pp change on Pet at k = 4, with a seed interval below zero and Holm significance in 5/5 runs. The fixed setting also reduced CUB scores at the larger support sizes, with fewer Holm-significant runs. The CIFAR-10 intervals at the changed settings crossed zero.

Replacing the selected starting prompt with the generic template `a photo of a {}.` and reselecting hyperparameters on validation lowered the zero-shot score on every dataset. The clearest text-init loss was on Pet at k = 1, and Pet’s mix lost accuracy with negative seed intervals and Holm-significant results throughout the grid. CIFAR-10’s mix also lost mean accuracy throughout, with less consistent paired significance at larger k. CUB’s starting prompt is itself a single template, so its rows measure sensitivity to wording. CUB text-init effects were small with seed intervals spanning zero, while the mix lost mean accuracy at every k. The prompt-independent linear-probe control was unchanged, as expected.

### 7.8 Error analysis (R23)

<!-- BEGIN R24:r23 -->

**R23 CUB-200-2011 species outcomes.** Per-species top-1 accuracy (per-class recall) on CUB-200-2011 at k = 16 on a separate seed-42 draw. Mix relative to the linear probe.

| Outcome | Species | Share |
| --- | --- | --- |
| Improved | 118 | 59.00% |
| Unchanged | 47 | 23.50% |
| Degraded | 35 | 17.50% |

Source: `outputs/metrics/cub200/per_class_comparison_200.csv`.

**R23 largest species gains and losses.** Per-species top-1 accuracy (per-class recall) on CUB-200-2011 at k = 16 on a separate seed-42 draw.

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

R23 compares mix with the linear probe at k = 16 on a separate seed-42 support draw outside the R20 seed set. The R23 species outcomes table records 118 improvements, 47 unchanged species, and 35 declines. The largest-gains-and-losses table shows a +30.00 pp gain for Northern Fulmar and a -31.03 pp loss for Red cockaded Woodpecker. American Three toed Woodpecker also gained, while Whip poor Will lost accuracy. Elegant Tern and Yellow bellied Flycatcher remained unchanged, with many images of each still misclassified. [R23 draw and error analysis](../outputs/metrics/cub200/error_analysis_summary.md)

The legacy exploratory qualitative grid shows reported recoveries such as Blue Grosbeak and White throated Sparrow, alongside persistent confusions between similar birds, including Downy Woodpecker and American Three toed Woodpecker. Cluttered habitat, occlusion, and atypical pose also recur in the inspected errors. These are visual hypotheses, not tested causes. The legacy grouping heuristic does not establish genus, habitat effects or occlusion. Its full per-image prediction provenance is unavailable in the saved R23 outputs, so its grid remains provisional; the verified R20 records below provide run-aligned prediction evidence.

![CUB-200-2011 per-class gains and failures](../outputs/figures/cub200_per_class_gains_and_failures.png)

![CUB-200-2011 qualitative error analysis grid](../outputs/figures/cub200_error_analysis_grid.png)

<!-- BEGIN R24:r20-examples -->

**Traceable R20 examples.** CUB-200-2011, k=16, support seed 0. First IDs in lexical order within six recovered, five regressed and five jointly wrong cases; this is a descriptive sample, not a prevalence estimate. Ground truth and both predictions are verified from paired sidecars. Image pixels were not inspected for these records, so no visual cause is inferred.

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

The R23 species CSV counts (118 improved, 47 unchanged, 35 degraded) are descriptive of the separately reported seed-42 run. They sum to 200 and are internally consistent with the CSV deltas, but cannot be independently reconstructed without its full prediction sidecars. They do not estimate the distribution of species gains across R20 support seeds.

### 7.9 Cross-dataset comparability

Results on different datasets are not directly comparable. Pet uses mean per-class accuracy, while CIFAR-10 and CUB-200-2011 use top-1 accuracy. Class counts, recognition difficulty, and the starting prompts also differ. Interpret the paired deltas within a dataset and use the cross-dataset pattern to identify conditions worth testing again.

### 7.10 Limitations, trade-offs and next steps

The seed intervals measure sensitivity to support sampling on a shared validation and test split. They leave uncertainty across alternative validation splits and deployments unmeasured. The test-image bootstrap conditions on a particular fitted model. Repeated selection on a small validation set can favour settings specific to that partition, and the study covers one frozen checkpoint and a fixed set of prompts.

Text initialization requires fitting a head within the chosen SGD budget. Mix requires evaluating both score sources and using labeled validation data to choose their relative influence. Its aggregate benefit can coexist with species-level losses. A follow-up should repeat validation selection on predeclared splits, vary the SGD budget to test how long the initialization effect persists, and check whether the CUB gains and losses recur across support draws.

## 8. Application demonstration

The local Gradio app provides zero-shot image classification for user-supplied candidate labels, text-to-image gallery search, and image-to-image gallery search. The current gallery contains three deterministic examples for each of 37 Oxford-IIIT Pet classes, sampled only from official `trainval` (111 images total); it excludes the held-out test images. Embeddings are pinned to the same model revision as evaluation. Similarity scores are relative ranking signals, not calibrated probabilities. Uploaded query images are used for inference and are not added to the gallery.

Build the gallery with `uv run clip-gallery --count-per-class 3`, then launch with `uv run python app.py`. The manifest is `data/gallery/oxford-pets/manifest.json`; gallery images and embeddings remain local and ignored by Git.

## 9. Limitations and conclusion

The few-shot study supports text initialization over the matched random initialization under the fixed 200-update budget, especially at low k. This does not establish superiority over a converged probe or zero-shot classifier: text-init remains below zero-shot on Pet throughout the tested range. Mixing zero-shot with the converged probe improves the mean over the probe in every tested cell, while its advantage over zero-shot is small or inconclusive at the earliest CIFAR-10 and Pet shot counts. On CUB it grows from +1.87 pp at k=1 to +19.13 pp at k=16 relative to its own zero-shot reference. These are within-dataset differences, not evidence that a higher absolute score on one dataset implies a better model.

The frozen checkpoint, shared validation split, repeated grid selection and small support sets limit generalization. Seed intervals measure support-draw variation, while image bootstrap intervals condition on a fitted model; neither captures deployment shift. Pet uses MPCA, whereas McNemar tests per-image top-1 correctness. Seed-level paired tests share the same test images and are not independent replications across datasets. The Pet non-monotonic result illustrates sensitivity to the pooled-arm validation objective. Future preregistered work should vary validation splits and optimization budgets without replacing current settings after observing test results. The legacy R23 grid remains exploratory and provisional where full sidecars are absent.

## 10. Reproducibility artifacts

**Stage-specific provenance.** R20 test JSONs record Python 3.13.16 on Linux (Kaggle), torch 2.11.0+cu130, torchvision 0.26.0+cu130, NumPy 2.1.3, scikit-learn 1.6.1 and sentence-transformers 5.7.0; heads use CPU. This differs from the historical prompt-study environment and the supported local Python 3.11 environment in pyproject.toml. Preserve the saved environment and freeze hashes when interpreting historical outputs; a fresh local check validates saved artifacts and does not recreate the Kaggle execution. R21 carries its own per-run environment records.

**R25 handoff.** This Markdown is the shared Results & Discussion source for Hiếu. The official Moodle IEEE Conference template and its rendered PDF must still be checked in R25; no PDF/template compliance is claimed here.

**Artifact-only reproduction (no model/data download):** from the repository root, run `python -m clip_lab.publication`, then `python -m clip_lab.results_report --check reports/final-report.md`. To regenerate publication derivatives, use `python -m clip_lab.publication --write`, `python -m clip_lab.fewshot_reporting`, and `python -m clip_lab.results_report --update-report reports/final-report.md`. The first command verifies the 303 frozen rows and paired qualitative evidence. Full model execution remains the R20/R21 path in README and requires data and compute.

**Local artifact-only evidence:** [local-reproduction.json](../outputs/metrics/publication/local-reproduction.json) records a clean git-archive checkout plus the implementation overlay, a fresh isolated Python 3.11 environment, dependency versions, source hashes and command exit codes. It verifies saved evidence rather than retraining models.

**R29 clean Colab (saved-artifact path):** executed successfully via Google Colab CLI on a fresh CPU Standard runtime. [Colab evidence](../outputs/metrics/publication/colab-reproduction.json) records the transferred source hashes, base revision, runtime and isolated Python environments, commands and outcomes. Publication validation, report check and six targeted tests passed. This verifies the artifact-only path; it does not claim a new R20/R21 model run or a complete GPU benchmark reproduction. The runtime was released after evidence retrieval.


- **Historical prompt-study run environment (not the R20/R21 execution environment):** Python 3.11.15, macOS 27.2 arm64, PyTorch 2.15.0, Torchvision 0.29.2, Sentence Transformers 5.7.0, scikit-learn 1.9.1, NumPy 2.4.6; inference device MPS.
- [Final comparison CSV](../outputs/metrics/prompt-comparison.csv)
- [Per-class comparison CSV](../outputs/metrics/per-class-comparison.csv)
- [Prompt comparison figure](../outputs/figures/prompt-comparison.png)
- CIFAR-10 final run: `cifar10_final_test_20261120T174904Z`
- Oxford-IIIT Pet final run: `oxford_iiit_pet_final_test_20261120T171843Z`
- Selection JSONs and full run JSONs are under `outputs/metrics/<dataset>/`.
- [CUB-200-2011 error analysis summary & 200-species table](../outputs/metrics/cub200/error_analysis_summary.md) ([CSV](../outputs/metrics/cub200/per_class_comparison_200.csv))
- CUB-200-2011 error figures: [per-class gains](../outputs/figures/cub200_per_class_gains_and_failures.png) and [16-image error grid](../outputs/figures/cub200_error_analysis_grid.png)
- Few-shot tables and sources are in [r24-results-tables.md](../outputs/metrics/fewshot/r24-results-tables.md). The [table generator](../src/clip_lab/results_report.py) reads the saved metrics from the repository root.

```sh
PYTHONPATH=src python -m clip_lab.results_report --update-report reports/final-report.md
PYTHONPATH=src python -m clip_lab.results_report --check reports/final-report.md
```

### Repeat the R29 artifact check using Colab CLI

Use the project environment to package the current working tree, then a fresh CPU runtime. CLI authentication must already be available. These commands transfer saved evidence without a private GitHub token.

```sh
python examples/package_publication.py
colab new -s lab3-r29
colab upload -s lab3-r29 outputs/tmp/lab3-publication.tar.gz /content/lab3-publication.tar.gz
colab exec -s lab3-r29 -f examples/colab_publication_check.py
colab download -s lab3-r29 /content/r29-evidence.json outputs/metrics/publication/colab-reproduction.json
colab stop -s lab3-r29
```

Retrieve evidence even if a check fails, and release the created runtime after retrieval. The remote script verifies the snapshot digest and refuses to reuse an existing publication workspace.
