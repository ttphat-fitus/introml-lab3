## Context

See `proposal.md` for motivation and task ownership. The project board dated 19 November assigns Phát R09, R14–R17, and R24. R24 and the full experiment sweep are Week 3 work.

At `main@247d084`, `load_benchmark` exposes validation/test only, `ClipModel` returns normalized projected embeddings, and `_metric_result` removes per-example predictions. The initial prompt experiment is complete. Its test results have already been observed; the new study must describe this history accurately while keeping new method selection on validation only. The archived OpenSpec task list is historical; the project board remains the team's task ownership reference.


## Goals / Non-Goals

**Goals:** Deliver a standalone method layer with stable feature/result contracts so Phát can complete the owned coding tasks while Khoa and Thông integrate their work. Make the initialization comparison causal enough to interpret, sampling reproducible, and validation selection auditable.

**Non-Goals:** Extract all dataset features, implement CUB loading, build Khoa's final CLI, implement Thông's statistical tests, execute the Week 3 test sweep. Revise the Gradio app or historical benchmark values. Present a text initialization or logit mixture as novel relative to the entire literature without a separate literature assessment.

## Decisions

### 1. Freeze the R09 protocol before method selection

Create `reports/fewshot-protocol.md` and `configs/fewshot/protocol-v1.yaml` before running new method selection. Record:

- H1: at k = 1, 2, 4, text initialization can improve the primary score over a matched random initialization after a fixed training budget. k = 8, 16 provides the rest of the declared learning curve.
- H2: a validation-selected mixture can improve over the reference few-shot probe and recover or exceed the zero-shot endpoint in the low-shot regime. Endpoint selections and negative results are valid outcomes.
- k = `[1, 2, 4, 8, 16]`; sampling seeds = `[0, 1, 2, 3, 4]`; split seed = `42`, validation fraction = `0.1`, preserving the existing validation identities for CIFAR-10 and Pets.
- Primary metric: CIFAR-10 top-1, Pets MPCA, CUB top-1. Always also report all three classification metrics and per-class outcomes. This is a new few-shot protocol; the completed prompt study retains its original selection rule.
- New methods are tuned on validation only; final hypothesis assessment and uncertainty are deferred to R19/R20. Explicitly disclose that zero-shot test scores are already known from the earlier study.

Alternative considered: reuse the prompt-only sign-off as a few-shot protocol. Rejected because it does not define sampling, optimizer controls, calibration, or statistics.

### 2. Use projected 512-dimensional features for every adaptation arm

Image features and text classifier rows are float arrays with L2-normalized rows from the pinned Sentence Transformers model. Classifier scores have shape `[N, C]`. This permits direct text initialization and matches the feature space already returned by the shared wrapper.

The paper's ViT linear probe uses 768-dimensional features before projection (arXiv Appendix A.3). Our 512-dimensional probe is a project baseline, not an exact reproduction of that probe. Do not mix these feature spaces across methods or label the resulting comparison as paper reproduction. R05 remains the separate OpenAI zero-shot reproduction task.

For the few-shot zero-shot endpoint, select among the existing baseline and preregistered prompt candidates using their validation scores. Existing CIFAR-10 validation favors the paper-release baseline (89.90%) over `thumbnail` (89.66%); Pets favors `task_aware_ensemble` (86.41%). Record these as the new study's starting prompts without changing the historical candidate-selection JSONs. CUB requires an explicitly supplied, versioned prompt configuration from R12; missing CUB inputs produce an actionable error rather than substitution.

Alternative considered: cache 768-dimensional image features and use 512-dimensional text rows to initialize a head. Rejected because the weights would have incompatible dimensions; a learned bridge would create an additional method and confound this scope.

### 3. Define a small feature interchange contract for R13 and R18

Add `src/clip_lab/fewshot/` modules for contracts, sampling, classifiers, selection, and artifacts. A `FeaturePartition` holds `features`, `targets`, and `sample_ids`; a `FeatureBundle` groups the eligible `train_pool` and `validation`, with optional `test` for future consumers. Metadata contains dataset/version, canonical class names, immutable model ID/revision, feature space `projected_l2_512`, preprocessing hash, split seed/fraction, source split, and content digests.

Use a JSON manifest plus NPZ arrays for cache interchange (`allow_pickle=False`). Canonical identities cover IDs, labels, feature bytes, dtype/shape, model/preprocessing, and class order. Normalize relative paths to POSIX form at serialization; keep actual paths outside semantic content hashes so moving a cache does not change its identity. Validate dimensions, finiteness, norms within documented tolerance, class support, unique IDs, labels, and disjoint train/validation identities before fitting. Methods work from in-memory partitions as well as validated cache manifests so Khoa can integrate without duplicated algorithms. The selection API receives only train/validation views; it does not materialize optional test arrays.

R13 owns producing the cache from source datasets. The required eligible training pool is the complement of the recorded validation partition, not the full official train/trainval split. For CUB, R11 must honor `train_test_split.txt`; a naive ImageFolder split over all images is not acceptable.

Alternative considered: make Phát depend on an unspecified future cache format. Rejected because it blocks the owned method work and creates incompatible handoffs.

### 4. Sample deterministically by stable identity

Sort each class's eligible examples by sample ID, then generate a per-class permutation derived from the sampling seed and canonical class index. Use the first k identities from that ordering; return both cache row indices and canonical selected IDs. Store the selection manifest for all five k values and seeds. Assert exact counts, no duplicates, no validation/test intersection, and identical selections across methods. Reordering the input cache must preserve selected identities. A class with fewer than max-k eligible examples fails with its name/count; never silently duplicate samples.

Alternative considered: a fresh RNG draw for every k. Rejected because it makes the learning curve unnecessarily noisy and weakens paired comparisons.

### 5. Separate the converged probe reference from the initialization experiment

R15 reference: scikit-learn multiclass logistic regression with L2 regularization and intercept, L-BFGS, tolerance `1e-6`, and maximum `5000` iterations. C grid = `[0.001, 0.01, 0.1, 1, 10, 100, 1000]`. Treat convergence warnings/non-finite solutions as failed candidates, retain diagnostics, and do not choose them. Align returned coefficient/score columns to the configured class order. Use only sampled training examples for fitting.

R16 comparison: two PyTorch linear heads on CPU in float64 with full-batch deterministic SGD for exactly `200` steps, no momentum, mean cross-entropy plus `lambda / 2 * ||W||_F^2`, with bias unregularized. Text initialization uses unit text rows and zero bias; random initialization uses seeded Gaussian rows normalized to the same row norm and zero bias. Both arms share data, precision, optimizer, update count, learning rate, and lambda.

Preregister learning rates `[0.01, 0.1, 1.0]` and lambdas `[0.0, 0.001, 0.01, 0.1]`. Select one shared pair per dataset/k using mean validation primary metric across all five seeds and both initialization arms. Mean macro-F1 is the tie-breaker; the final tie is the listed grid order. Retain the complete per-arm results and training-loss diagnostics. Store zero-update text predictions for the zero-shot equivalence check. Random generators are local; helpers must not leak global RNG state into downstream runs.

A convex objective optimized to convergence can erase initialization effects. The finite-budget matched control isolates initialization under a specified budget; the converged R15 reference contextualizes any gains. A text-vs-L-BFGS difference alone is not evidence that initialization caused improvement. Text initialization is not a persistent prior, and this version does not add a prior penalty toward text weights.

Alternative considered: compare text-initialized SGD only with converged L-BFGS. Rejected because optimizer and stopping differences confound the initialization claim.

### 6. Make logit scales and endpoint semantics explicit

For normalized image feature `x` and text classifier `T`, compute `z_zs = beta * (x @ T.T)`. The fitted R15 classifier supplies `z_lp`. Mix `z_mix = (1 - alpha) * z_zs + alpha * z_lp`.

Preregister alpha `[0, 0.25, 0.5, 0.75, 1]` and beta `[1, 10, 100]`. Select the R15 C first using validation across the five seeds; then select alpha/beta over those fitted classifiers using the same seed-mean rule. Report component identities and both parameters; alpha zero means a zero-shot endpoint, alpha one means an LP endpoint. Canonical grid order makes exact duplicate endpoint ties deterministic.

Alternative considered: mix raw cosine similarities and uncalibrated LP logits without recording scale. Rejected because alpha would obscure a major numerical mismatch. A validation-calibrated mixture is a project adaptation baseline, not a claim of general novelty.

### 7. Export immutable selection and paired prediction artifacts

New output families include `zero_shot`, `linear_probe`, `random_init_sgd`, `text_init_sgd`, and `logit_mix`. Each validation candidate run records dataset, split, k, seed, selected training IDs, feature/prompt/configuration hashes, all metrics, convergence/training diagnostics, actual environment, and a prediction artifact reference.

Write prediction JSONL containing `sample_id`, integer `y_true`, and `y_pred`, with class names in the enclosing manifest. Store a SHA-256 digest and ordered sample-population identity. Before writing, verify the prediction records reproduce the aggregate metrics. Extend the existing zero-shot output path to retain these records instead of discarding predictions, without changing the established metric definitions or numeric score computation.

The freeze JSON contains complete grids, deterministic selection rule, all required seeds/k, shared initialization settings, chosen C/alpha/beta, feature/split/preprocessing/model identities, rendered prompt identity including species metadata, and selected training IDs. Hash canonical JSON. Expose a validator for R18 to reject mismatches before future final evaluation. Test-result inputs cannot enter selection. Use explicit schema versions; retain aggregate report support for historical JSONs while reporting that paired statistics are unavailable when predictions are absent. Never backfill individual predictions from a confusion matrix.

Alternative considered: export only mean/std and confusion matrices. Rejected because paired bootstrap and McNemar need corresponding per-example outcomes.


## Risks / Trade-offs

- Small validation sets can overfit the grids → preregister compact grids, use all seeds, disclose selection cost, and reserve statistical conclusions for R19/R20.
- 512-dimensional probes differ from the paper's 768-dimensional probe → keep reference labels and descriptions explicit and compare all project arms in the same space.
- Fixed-budget initialization differences can vanish at convergence → report the optimization regime and converged reference; allow null/negative findings.
- Historical zero-shot test scores are known → do not call the test partition never inspected; do not use it for new method selection or claim independent fresh dataset selection.
- Khoa/Thông inputs may not exist yet → complete method correctness on clearly labeled deterministic fixtures, provide concrete handoff formats, and identify the actual data inputs needed for a benchmark run.
- CPU float64 head fitting adds work → cache image features once through R13; heads are small and independent of GPU training. No new model downloads are required for method unit tests.
- Existing final JSONs lack predictions and contain Windows-style references → preserve originals; use portable paths and new schema versions for new outputs, and document historical provenance limitations.

## Migration Plan

1. Add R09 protocol/config and interface contracts before validation selection.
2. Add sampling and classifier modules with deterministic fixture tests, then validation selection and artifact export.
3. Integrate prediction persistence into new zero-shot outputs; verify existing aggregate reporting still reads historical artifacts.
4. Provide an executable validation handoff example using the feature bundle contract. Run a real validation smoke when a compatible R13 cache exists; otherwise attach the exact missing input and fixture evidence, without inventing dataset results.
5. Document the public APIs and update implementation status for the owned tasks. Hand off the CLI/statistics interfaces for R18/R19.
6. R20 later consumes frozen settings for the full test sweep. No new test-driven retuning is part of this change.

Rollback consists of removing the additive few-shot modules/configs and restoring the isolated prediction-writing integration. Preserve historical outputs and user work such as the existing `.gitignore` change throughout.
