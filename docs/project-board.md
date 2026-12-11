# Contributions and submission materials

The project studies text initialization and calibrated logit mixing on frozen CLIP features. It includes a separate zero-shot classification and retrieval demonstration.

## Contributors

| Contributor | Responsibility | Main evidence |
|---|---|---|
| Nguyễn Trung Hiếu | Paper analysis, results integration and scientific report | `reports/paper-review.md`, `docs/reports/` |
| Trần Đình Khoa | Repository integration, data loading, feature cache, experiment runner and application | `src/clip_lab/`, `app.py`, `notebooks/` |
| Trịnh Tấn Phát | Few-shot protocol, sampling, classifiers and results interpretation | `configs/fewshot/`, `src/clip_lab/fewshot/`, report methods/results |
| Lê Minh Đức | Dataset evaluation, visualization and error analysis | `configs/eval/`, `outputs/figures/`, report dataset/error sections |
| Lại Minh Thông | Official-model reproduction, statistical analysis and ablations | `reports/r05-openai-reproduction.md`, `outputs/metrics/ablation/`, `src/clip_lab/statistics.py` |

Responsibilities overlap where implementation and analysis were integrated. This table describes contributions, not an assertion of independent reviewer approval.

## Submission materials

- Scientific report: [report.pdf](../report.pdf); editable [IEEE source](reports/main.tex).
- Installation and execution: [README](../README.md).
- Experiment protocol and configurations: [few-shot protocol](../reports/fewshot-protocol.md), `configs/`.
- Recorded evidence: `outputs/metrics/`, including frozen selections and paired test predictions.
- Dataset access: [dataset guide](../data/README.md), including the public CUB mirror.
- Presentation plan: [outline](../reports/presentation-outline.md). The outline does not establish delivery of a recorded video.

No submission receipt, video-delivery status or independent approval is inferred from the presence of source files. Historical issue tracking and scheduling remain in repository history and GitHub Issues rather than the submission guide.
