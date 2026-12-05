## 1. Publication evidence contracts

- [x] 1.1 Add read-only validation for declared dataset/metric/arm/k/seed populations, duplicate rows and compatible frozen input identities; preserve the single-run zero-shot reference.
- [x] 1.2 Add meaningful failure tests for missing/duplicate seeds, mislabeled mixture components, incompatible inputs and stale generated report blocks.

## 2. R22 and R23 evidence integration

- [x] 2.1 Coordinate compatible R22 integration with Đức; use the actual zero-shot plus linear-probe mixture label consistently in figures and Markdown/LaTeX summaries, with dataset primary metrics and sample SD across the five declared seeds.
- [x] 2.2 Check R22 numeric summaries against R20/R24 sources, inspect regenerated figure readability, and insert the accepted accuracy curve with an explicit caption and source revision into the report.
- [x] 2.3 Add a traceable index for 10–20 qualitative examples from saved paired predictions, recording IDs, truth, both predictions and support/run metadata; keep any retained seed-42 R23 analysis explicitly exploratory.
- [x] 2.4 Check the retained species counts and example claims against actual records, qualify visual-cause hypotheses, and preserve improved, unchanged and degraded outcomes without refitting models.

## 3. Complete shared R24 interpretation

- [x] 3.1 Generate a compact Pet k=1/k=2 selection diagnostic from freeze/selection snapshots showing chosen lr, penalty, steps, arm scores and pooled-arm objective.
- [x] 3.2 Replace the Pet placeholder with an evidence-backed explanation of selection sensitivity and non-monotonic test performance; separate observations from causal hypotheses and retain negative results.
- [x] 3.3 Finalize the Phát-authored method and H1/H2 interpretation with Hiếu: matched finite-budget controls, mixture components, endpoint outcomes and practical effect sizes.
- [x] 3.4 Check uncertainty and significance wording, including seed CIs versus image bootstrap, MPCA versus McNemar correctness, and within-dataset rather than direct cross-dataset comparisons.
- [x] 3.5 Reconcile report introduction, three-dataset setup, R05 reference context, overall conclusion and stage-specific reproduction environments; retain valid generated table blocks.
- [x] 3.6 Run the report generator/check and relevant test suite, check figure/source links and remove resolved publication placeholders; hand the coherent R24 source to Hiếu for R25 without claiming the PDF conversion is complete.

## 4. Phát’s R28 and R29 contribution

- [x] 4.1 Update Phát’s segment of the presentation outline with R16/R17 equations, the matched control, within-dataset results, the Pet caveat and limitations; align it with the final R24 text.
- [x] 4.2 Execute an artifact-only reproduction path in a clean temporary checkout/environment using documented commands; capture revision, environment, outcomes and failures as reproducibility evidence, not a personal review report.
- [x] 4.3 Execute Phát’s clean-Colab reproduction path when access is available and record observed results; otherwise keep this task pending with the exact external prerequisite and never infer success from local execution.

R29 saved-artifact execution completed on a fresh Colab CLI CPU runtime. Evidence: outputs/metrics/publication/colab-reproduction.json. Scope: publication checks and six targeted tests, without model retraining or dataset downloads.
