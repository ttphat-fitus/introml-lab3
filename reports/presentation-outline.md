# Research presentation and demonstration

Target duration: 24 minutes, leaving six minutes within a 30-minute presentation window. This outline describes the presentation; it is not a completed video artifact.

| Duration | Presenter | Topic |
|---|---|---|
| 4 min | Nguyễn Trung Hiếu | CLIP paper, zero-shot transfer and research questions |
| 4 min | Trần Đình Khoa | Architecture, reproducible workflow and application |
| 5 min | Trịnh Tấn Phát | Matched initialization experiment and calibrated logit mix |
| 4 min | Lê Minh Đức | Dataset differences, scaling curves and paired error examples |
| 5 min | Lại Minh Thông | Official-model reproduction, uncertainty and ablations |
| 2 min | Team | Limitations and conclusion |

## Scientific narrative

1. Explain why a low-shot linear probe can underperform a zero-shot classifier.
2. Define frozen, normalized image/text features and the shared support sets.
3. Compare text and random initialization under the same 200-update budget. Distinguish this controlled comparison from the converged linear-probe reference.
4. Define `(1-alpha) * beta * cosine + alpha * LP_logits`; calibration uses validation labels. The mixture uses the converged probe, not the text-initialized head.
5. Present within-dataset differences. At 16 shots, mixture gains over zero-shot are +1.83 pp on CIFAR-10, +2.00 pp MPCA on Pet and +19.13 pp on CUB. Low-shot CIFAR/Pet gains can be inconclusive.
6. Explain Pet's nonmonotonic text-init curve through the pooled validation selection objective, without claiming that additional labels inherently reduce accuracy.
7. Show paired seed-0 CUB cases, including improvements and regressions. Distinguish selected image examples from prevalence estimates.
8. Explain seed intervals, conditional test-image bootstrap and the limitation of top-1 McNemar evidence for Pet MPCA.

## Demonstration

Build the gallery and launch the application using the root README. Prepare one uploaded image and a short set of candidate labels, then demonstrate text or image retrieval. Describe the output as similarity/ranking scores, not calibrated probabilities. The application uses zero-shot embeddings and does not establish deployment of the evaluated few-shot improvement.

## Reproducibility segment

Show `python -m clip_lab.publication` and the source/report verification commands from the README. Saved-artifact verification does not retrain CLIP or repeat the full experiment. Refer to the report for scientific conclusions and to the documentation index for exact commands and evidence paths.
