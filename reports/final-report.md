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

This project studies manual prompt wording while keeping model weights frozen. Because labeled validation data selects the prompt strategy, the method is described as **validation-selected zero-shot inference**, not dataset-free adaptation.

## 3. Paper method and related work

CLIP has an image encoder and a text encoder. During pretraining, matched image-caption embeddings are brought together and mismatched pairs in the batch are separated with a symmetric contrastive objective. At inference, class names are inserted into prompt templates; normalized text embeddings are compared with normalized image embeddings using cosine similarity. Multiple templates can be combined into one class representation.

CoOp replaces hand-written context with learned continuous prompt tokens. CoCoOp adds an image-conditioned context network to improve transfer to unseen classes. Both train prompt parameters; this project instead keeps CLIP frozen and compares a small preregistered set of manual templates. See [paper-review.md](paper-review.md) for the related-work notes and citations.

## 4. Datasets and protocol

| Dataset | Source/split | Classes | Validation protocol | Terms |
|---|---|---:|---|---|
| CIFAR-10 | Official train/test partitions | 10 | Stratified 10% of official train, seed 42; official test untouched | Follow [dataset guidance](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Oxford-IIIT Pet | Official trainval/test partitions | 37 | Stratified 10% of official trainval, seed 42; official test untouched | CC BY-SA 4.0; image copyright remains with original owners |

The model was `sentence-transformers/clip-ViT-B-32`, revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`. The paper-release prompt templates are pinned to OpenAI/CLIP revision `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. Prompt candidates and selection rules were fixed before evaluation. Top-1 validation accuracy selected the strategy, with macro-F1 as tie-breaker. Both choices were frozen before opening either official test split. Full sign-off and selection records are in [research-protocol.md](research-protocol.md).

The Oxford source archives used for the run matched the official Torchvision MD5 metadata: images `5c4f3ee8e5d25df40f4fd59a7f44e54c`; annotations `95a8c909bbe2e81eed6a22bccdf3f68f`. The slow Oxford endpoint required an Academic Torrents transport mirror; the archives were checksum-verified before use. Dataset files are local and are not committed.

## 5. Hypothesis and validation selections

**Hypothesis:** task-aware manual prompts and their embedding ensemble may improve over the paper-release prompt baseline, with different effects on general-object CIFAR-10 and fine-grained Oxford-IIIT Pet.

| Dataset | Validation count | Baseline top-1 / macro-F1 | Selected candidate | Selected top-1 / macro-F1 |
|---|---:|---:|---|---:|
| CIFAR-10 | 5,000 | 89.90% / 89.89% | `thumbnail` | 89.66% / 89.65% |
| Oxford-IIIT Pet | 368 | 84.78% / 84.31% | `task_aware_ensemble` | 86.41% / 86.13% |

These validation results document prompt selection only; final performance is measured on the separate official test splits below.

## 6. Final test results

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

The CIFAR-10 baseline is therefore about 1.5 points below the paper, while the Oxford-IIIT Pet baseline is within a few tenths of a point. Differences in checkpoint release (`sentence-transformers/clip-ViT-B-32` vs. OpenAI's release), image preprocessing, and prompt protocol still prevent treating the paper's values as a direct reproduction; they remain separate external references. The paper’s 95.1% CIFAR-10 figure is a linear probe result (Table 10: logistic regression trained on the full labeled training set) and is not a valid reference for zero-shot results. See [paper-reference-results.csv](paper-reference-results.csv).

### Error observations

- CIFAR-10’s largest selected-run confusion was deer predicted as horse (117 images); cat/dog confusions were also frequent. This is consistent with visually similar classes remaining difficult under zero-shot prompts.
- Oxford-IIIT Pet errors remained concentrated among visually similar cat breeds; the selected run most often confused Birman with Ragdoll (46 images) and British Shorthair with Russian Blue (33 images).
- Full per-class precision/recall/F1 and confusion matrices are in the final test JSONs and [per-class-comparison.csv](../outputs/metrics/per-class-comparison.csv).
- On CUB-200-2011 ($k = 16$, seed 42; using R20's validation-selected hyperparameters $C = 100$, $\alpha = 0.25$, $\beta = 10$), the adapted `Mix` classifier improved per-class accuracy on **118 / 200** species (59.0%), left **47 / 200** (23.5%) unchanged, and degraded on **35 / 200** (17.5%) relative to the Linear Probe baseline:
  - *Largest gains:* Species with distinctive silhouettes or bold plumage contrasts improved sharply, led by Northern Fulmar (46.7% → 76.7%, +30.0 pp), American Three-toed Woodpecker (75.0% → 95.0%, +20.0 pp), and Acadian Flycatcher (34.5% → 51.7%, +17.2 pp).
  - *Persistent fine-grained failures:* Closely related congeners (e.g., Elegant Tern at 23.3%, Common Tern at 30.0%, Yellow-bellied Flycatcher at 31.0%, and Clay-colored Sparrow dropping 44.8% → 34.5%) remained limited by `clip-ViT-B-32`'s 224×224 (32×32 patch) spatial resolution blurring subtle bill and wing-bar cues.
  - *Qualitative error modes:* Inspecting 16 representative errors shows four recurring patterns: intra-genus sibling confusion (Downy Woodpecker → American Three-toed Woodpecker, Bohemian Waxwing → Cedar Waxwing), background/habitat bias in cluttered frames (Bank Swallow in dense leaves, Black-throated Sparrow on desert rock), scale/occlusion ambiguity (Common Raven ↔ Fish Crow), and low-shot overfitting recovered by `Mix` (Blue Grosbeak, White-throated Sparrow, American Goldfinch).
- Full CUB-200-2011 per-class deltas and 16-panel error visualizations are documented in [error_analysis_summary.md](../outputs/metrics/cub200/error_analysis_summary.md) and [per_class_comparison_200.csv](../outputs/metrics/cub200/per_class_comparison_200.csv).

![CUB-200-2011 per-class gains and failures](../outputs/figures/cub200_per_class_gains_and_failures.png)

![CUB-200-2011 qualitative error analysis grid](../outputs/figures/cub200_error_analysis_grid.png)

## 7. Application demonstration

The local Gradio app provides zero-shot image classification for user-supplied candidate labels, text-to-image gallery search, and image-to-image gallery search. The current gallery contains three deterministic examples for each of 37 Oxford-IIIT Pet classes, sampled only from official `trainval` (111 images total); it excludes the held-out test images. Embeddings are pinned to the same model revision as evaluation. Similarity scores are relative ranking signals, not calibrated probabilities. Uploaded query images are used for inference and are not added to the gallery.

Build the gallery with `uv run clip-gallery --count-per-class 3`, then launch with `uv run python app.py`. The manifest is `data/gallery/oxford-pets/manifest.json`; gallery images and embeddings remain local and ignored by Git.

## 8. Limitations and conclusion

This is a small prompt study over two benchmarks and one fixed B-32 checkpoint. Validation-based selection uses labeled examples and may overfit the selected validation split; the official test split remains held out from selection. The Sentence Transformers checkpoint, preprocessing, and prompt settings are not identical to every paper evaluation detail, so the original paper numbers are context only. Oxford breed confusions show that manual wording does not remove fine-grained class ambiguity, and the CIFAR-10 result shows that task-aware wording can be neutral or harmful.

The results support a dataset-dependent effect rather than a general prompt improvement. A reasonable next research step is to repeat the comparison over multiple predeclared validation seeds or compare learned prompt tuning such as CoOp under an explicitly budgeted training protocol.

## 9. Reproducibility artifacts

- **Run environment:** Python 3.11.15, macOS 27.2 arm64, PyTorch 2.15.0, Torchvision 0.29.2, Sentence Transformers 5.7.0, scikit-learn 1.9.1, NumPy 2.4.6; inference device MPS.
- [Final comparison CSV](../outputs/metrics/prompt-comparison.csv)
- [Per-class comparison CSV](../outputs/metrics/per-class-comparison.csv)
- [Prompt comparison figure](../outputs/figures/prompt-comparison.png)
- CIFAR-10 final run: `cifar10_final_test_20261120T174904Z`
- Oxford-IIIT Pet final run: `oxford_iiit_pet_final_test_20261120T171843Z`
- Selection JSONs and full run JSONs are under `outputs/metrics/<dataset>/`.
- [CUB-200-2011 error analysis summary & 200-species table](../outputs/metrics/cub200/error_analysis_summary.md) ([CSV](../outputs/metrics/cub200/per_class_comparison_200.csv))
- CUB-200-2011 error figures: [per-class gains](../outputs/figures/cub200_per_class_gains_and_failures.png) and [16-image error grid](../outputs/figures/cub200_error_analysis_grid.png)