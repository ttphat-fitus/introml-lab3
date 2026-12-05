# Lab 03 presentation and demo flow

Target: at most 30 minutes including all five members and demo. Reserve about 5 minutes for Phát’s improvements segment below. The earlier prompt-only flow is retained as historical preparation context; use the current team sequence for recording. Use the generated comparison chart and a live local demo.

| Time | Slide/step | Speaker | Content |
|---:|---|---|---|
| 0:00–0:25 | Paper card | Member 1 | CLIP title, Radford et al., arXiv date, ICML 2021, CORE/ICORE A*, research question |
| 0:25–1:05 | Problem and method | Member 1 | Fixed-label model limitation; image/text contrastive pretraining; text prompts enable zero-shot class comparison |
| 1:05–1:35 | Paper results and limits | Member 1 | Broad benchmark evaluation; paper-reported CIFAR-10 and Oxford Pets references; mention transfer varies by task |
| 1:35–2:00 | Related work | Member 3 | CoOp learns context vectors; CoCoOp conditions context on each image; this project uses manual prompts and no weight updates |
| 2:00–2:40 | Hypothesis and protocol | Member 2 | B-32 pinned revision, official prompt baseline, CIFAR-10/Oxford Pets, validation-only prompt selection, untouched official test splits |
| 2:40–3:35 | Research result | Member 3 | Show `outputs/figures/prompt-comparison.png`. CIFAR-10: 89.82% → 89.67% top-1 (−0.15 pp), macro-F1 89.80% → 89.65%. Oxford Pets: 87.54% → 88.42% top-1 (+0.87 pp), macro-F1 86.84% → 88.12%. The hypothesis held for Oxford Pets but not CIFAR-10. |
| 3:35–4:00 | Error analysis | Member 3 | Point out CIFAR-10 deer/horse and cat/dog errors, and Oxford cat-breed confusions such as Birman/Ragdoll; mention limited dataset and checkpoint scope. |
| 4:00–4:50 | Application demo | Member 4 | Classify one uploaded image with candidate labels, then show text-to-image or image-to-image top-k gallery search |
| 4:50–5:00 | Close | Member 5 | Summarize what was learned, how to reproduce it, and one next experiment |

## Demo prep checklist

- Run the gallery build once and keep the local index available.
- Launch the app at `127.0.0.1:7860`; keep one sample image ready.
- Open the final comparison JSON and chart before presenting.
- Say “similarity score,” not “probability.”
- Use the paper’s B-32 values only as external reference values, separate from project measurements.

## Current R28 team sequence

| Segment | Speaker | Suggested budget |
|---|---|---:|
| Paper, method and motivation | Hiếu | 4 min |
| Repository, commands and demo service | Khoa | 4 min |
| R16/R17 improvements and limitations | Phát | 5 min |
| Datasets, R22 plots and R23 examples | Đức | 4 min |
| Reproduction evidence and recorded demo | Thông | 5 min |
| Transitions and conclusion | Team | 2 min |

Total target 24 minutes, leaving margin within the 30-minute limit. Video production and IEEE PDF remain the assigned teammates’ deliverables.

## Phát — improvements segment (5 minutes)

1. **0:00–0:45, research question and shared inputs.** Frozen projected, unit-normalized 512d CLIP features; k=1,2,4,8,16 and support seeds 0–4. Fit on train_pool, select on validation, freeze before test. Show the converged L2 logistic probe as a reference. The encoders are never updated.
2. **0:45–1:45, R16 and the matched control.** Start a linear head at normalized text rows (zero bias) or seeded unit random rows. Both use the same support IDs, loss `cross_entropy + lambda/2 * ||W||²`, CPU float64 full-batch SGD and 200 updates. Choose one lr/lambda for the two arms using their pooled validation mean. H1 isolates initialization within this budget; a converged-probe comparison does not isolate initialization.
3. **1:45–2:45, R17.** Present `scores = (1-alpha) * beta * cosine + alpha * LP_logits`. Alpha=0 recovers zero-shot ranking; alpha=1 recovers the converged probe. Select alpha/beta on validation. The mixture does not consume the text-init SGD head. Show `outputs/figures/fewshot_accuracy_curves.png`; error bars are sample SD across support seeds, not confidence intervals. Zero-shot is one fixed run.
4. **2:45–3:45, evidence and negative outcomes.** At k=16, mix minus its own zero-shot is +1.83 pp on CIFAR-10, +2.00 pp MPCA on Pet, +19.13 pp top-1 on CUB. Do not rank datasets by absolute scores. Low-k CIFAR/Pet gains can be inconclusive. Text-init beats matched random but remains below Pet zero-shot throughout. Pet text-init drops 74.92% to 58.41% from k=1 to k=2: settings switch from lr=.1/lambda=.01 to lr=1/lambda=0 because selection optimizes both arms. This is selection sensitivity, not proof that more labels hurt.
5. **3:45–5:00, limits and reproducibility.** Explain seed CI versus conditional image bootstrap, and MPCA versus top-1 McNemar. Point to the 16 verified seed-0 CUB examples and distinguish the separate exploratory seed-42 grid. Run `python -m clip_lab.publication` and `python -m clip_lab.results_report --check reports/final-report.md` for saved-artifact verification. A local check is not a clean-Colab rerun. End with preregistered validation splits and optimization-budget experiments as future work.

Sources: `reports/final-report.md` Sections 7.1–7.10; frozen CSV/freeze/selection inputs; `outputs/metrics/publication/pet-selection-diagnostic.json` and `cub200-examples.json`. These are speaker notes, not a completed video or a claim of IEEE-template compliance.
