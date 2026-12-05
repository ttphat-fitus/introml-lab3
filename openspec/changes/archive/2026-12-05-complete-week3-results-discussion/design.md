## Context

See proposal.md for motivation. R20 and R21 frozen metrics, paired predictions and selection snapshots are committed. The R24 report contains generated table blocks and jointly authored prose. R22 belongs to Đức and PR #39 is now merged at 958996b; its publication fixes are included in this change; R23 is a separate seed-42 exploratory analysis. Phát owns the shared R24 interpretation, the improvements segment of R28 and a share of R29.

## Goals / Non-Goals

**Goals:** Publish consistent research evidence while retaining existing frozen inputs, report table markers and teammate ownership. Make verification commands read-only where possible and fail visibly on incomplete evidence.

**Non-Goals:** Refit or retune heads from test observations; redo the R20 sweep; take over the IEEE PDF, complete team video, dataset hosting or the full README workstream. Personal code-review reports are not repository deliverables.

## Decisions

1. Use frozen CSV, selection/freeze and paired prediction artifacts as the source of truth. Extend existing report verification with explicit population, method and identity checks. Reuse existing table generation instead of manually editing generated cells. Validate metrics and seed coverage before producing summaries.
2. Explain Pet using a compact reproducible diagnostic from selection snapshots: selected learning rate, penalty, update budget, validation text/random scores and pooled-arm objective for k=1 and k=2. Keep the 74.92% and 58.41% test observations separate from validation evidence. This documents selection sensitivity without a post-hoc training experiment or causal claim.
3. Coordinate R22 changes with Đức, then integrate corrected compatible figures into the R24 source. If the PR remains open, inspect its exact revision in an isolated checkout; do not merge or approve remotely. Use the same method labels in Markdown, LaTeX and PNG outputs, with separate text/random curves and dataset-specific primary metrics.
4. Prefer existing R20 paired predictions for run-aligned error examples. Preserve existing R23 seed-42 artifacts as explicitly exploratory rather than overwriting them under an R20 label. Add a machine-readable example index for any published grid: IDs, truth, LP/mix predictions, support seed, k, settings and source identity. Separate observed confusions from conjectures about habitat or occlusion. A saved exploratory grid without recoverable prediction provenance remains provisional.
5. Update the report as one coherent source: setup, datasets, hypotheses, R05 context, few-shot interpretation, limitations, conclusion and stage-specific environments. Keep Hiếu’s valid generated blocks and coordinate changes to shared prose. Distinguish sample SD, seed Student-t CI and conditional image bootstrap; retain the MPCA/McNemar distinction.
6. Extend the existing presentation outline with Phát’s segment and a speaking sequence covering equations, matched control, evidence, negative outcomes and limitations. Provide an artifact-only reproduction path for R29; a clean Colab execution is a separate recorded check and cannot be inferred from local tests.

## Risks / Trade-offs

- Shared report edits conflict → modify focused prose sections and regenerate marked blocks with the existing generator.
- Exploratory examples are mistaken for frozen aggregate evidence → carry run/support metadata into captions and the example index.
- Qualitative explanations exceed evidence → explicitly qualify hypotheses; preserve counterexamples and degraded species.
- Repeated selection and small validation populations exaggerate generality → state limitations; preserve all outcomes and avoid new test-driven choices.
- External Colab access or the Moodle template is unavailable → finish local executable checks and the R24 handoff; retain the external check as pending with the missing prerequisite.

## Migration Plan

Implement in a feature branch without modifying frozen R20/R21 results. Validate report generation and input contracts, integrate reviewed compatible R22 artifacts, then update prose and presentation references. Keep all generated changes reviewable in git. Rollback consists of reverting publication changes; the frozen study remains intact.
