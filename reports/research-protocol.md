# Research protocol — prompt strategy comparison

**Status:** approved on 8 November 2026 by the project lead on behalf of the team. Validation selection and final test comparison are complete; no test result was used to revise the frozen prompts.

## Question and hypothesis

Does a small task-aware set of human-written prompts improve CLIP zero-shot classification compared with the paper-release prompt templates when both use the same `sentence-transformers/clip-ViT-B-32` checkpoint? We expect the effect to differ between general-object CIFAR-10 and fine-grained Oxford-IIIT Pet.

The inference path remains zero-shot (no gradient updates or model fine-tuning), but prompt-set selection uses validation labels. We will describe the result as validation-selected zero-shot inference.

## Benchmark protocol

- CIFAR-10: use the official 50,000-image training partition to make a stratified 10% validation split; evaluate the untouched official 10,000-image test partition.
- Oxford-IIIT Pet: use the official `trainval` partition to make a stratified 10% validation split; evaluate the untouched official `test` partition.
- Use seed `42` for validation split generation. Record split counts and selected indices in each run's metadata.
- Baseline: use the class names and dataset-specific templates published in the pinned OpenAI/CLIP `data/prompts.md` revision recorded in `configs/prompts/`.
- Candidate prompt strategies are preregistered in `configs/experiments/prompt-strategies.yaml`. Select using validation top-1 accuracy; use macro-F1 as the tie-breaker. Freeze one strategy per dataset before test evaluation.
- Compare candidates with identical model revision, preprocessing, class order, and evaluation examples. Aggregate an ensemble by averaging normalized text embeddings and normalizing the result.
- Primary/secondary metrics: top-1 accuracy and macro-F1. Include per-class precision/recall/F1 and a confusion matrix for interpretation. Do not use the test split to choose prompts or revise the hypothesis.
- Show paper-reported CLIP results in a separate context table. They are not a direct baseline for the selected B-32 model.

## Candidate prompt families

- CIFAR-10: phrases describing the small, low-resolution image format, plus their configured embedding ensemble.
- Oxford-IIIT Pet: close-up/pet portrait wording and breed-oriented descriptions, plus their configured embedding ensemble.

The exact strings live in the version-controlled experiment config; do not add prompt variants after viewing test results.

## Frozen validation selections

The following choices were made using validation data only, then frozen before final test evaluation. The selected IDs and exact prompt strings are recorded in the selection JSONs, and the candidate bank remains in `configs/experiments/prompt-strategies.yaml`. The official test comparisons are reported in `reports/final-report.md`.

| Dataset | Validation count | Paper-release baseline top-1 / macro-F1 | Selected candidate | Candidate top-1 / macro-F1 | Selection record |
|---|---:|---:|---|---:|---|
| CIFAR-10 | 5,000 | 89.90% / 89.89% | `thumbnail` | 89.66% / 89.65% | `outputs/metrics/cifar10/selection_validation_20261107T172918Z.json` |
| Oxford-IIIT Pet | 368 | 84.78% / 84.31% | `task_aware_ensemble` | 86.41% / 86.13% | `outputs/metrics/oxford_iiit_pet/selection_validation_20261107T173816Z.json` |

Selection metric: top-1 accuracy; tie-breaker: macro-F1, followed by fewer templates and strategy ID. Candidate scores above are validation-only and are not final performance claims.

## Sign-off record

| Review | Owner(s) | Status |
|---|---|---|
| Hypothesis and comparison scope | Project lead on behalf of team | Approved 8 November 2026 via apply-change sign-off |
| Dataset source, class mapping, split protocol | Project lead on behalf of team | Approved 8 November 2026 via apply-change sign-off |
| Prompt list and validation selection rule | Project lead on behalf of team | Approved 8 November 2026 via apply-change sign-off |
| Test evaluation gate | Whole team represented by project lead | Approved 8 November 2026; final comparisons completed after validation freeze |
