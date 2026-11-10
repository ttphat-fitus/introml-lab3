# Lab 03 presentation and demo flow

Target: about 5 minutes, then questions. Use the generated comparison chart and a live local demo.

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
