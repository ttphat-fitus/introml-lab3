## 1. R09 — Research protocol and scope

- [x] 1.1 Write `reports/fewshot-protocol.md` with H1/H2, low-shot focus, all k/seeds, dataset primary metrics, known prior test exposure, and the distinction between the project 512-dimensional probe and the paper's pre-projection probe; cite the primary sources.
- [x] 1.2 Add `configs/fewshot/protocol-v1.yaml` with the exact sampling, C, SGD, alpha/beta grids, tie-break rules, and canonical configuration order defined in design.md before any new validation selection.
- [x] 1.3 Record the new zero-shot starting prompt identities using validation evidence, including the paper-release CIFAR-10 baseline and selected Pets ensemble; require an explicit R12 prompt input for CUB and preserve historical prompt-study artifacts.

## 2. R13/R18 handoff — Feature contracts owned by the method layer

- [x] 2.1 Add the few-shot package and in-memory partition/bundle contracts, exposing public APIs that Khoa can call from R18 without duplicating sampling or fitting logic.
- [x] 2.2 Add JSON/NPZ interchange validation with stable IDs, class order, label bounds, normalized finite 512-dimensional features, model/preprocessing identities, disjoint train/validation IDs, required class support, and content digests; keep optional test arrays outside selection inputs.
- [x] 2.3 Add focused tests for cache row reordering, dimension/revision/class-order mismatches, corruption, duplicate IDs, overlap, non-finite inputs, and missing required metadata, using deterministic fixtures without external downloads.

## 3. R14 — Deterministic nested k-shot sampling

- [x] 3.1 Implement class-wise identity-sorted sampling for k 1/2/4/8/16 and seeds 0/1/2/3/4 using the eligible training pool only, with nested prefixes and actionable insufficient-class errors.
- [x] 3.2 Export per-k/per-seed selected training IDs and row mappings with content identities that every classifier arm shares.
- [x] 3.3 Verify exact k per class, uniqueness, deterministic replay, row-order independence, nesting, shared selections across methods, and validation exclusion.

## 4. R15 — Regularized linear-probe reference

- [x] 4.1 Implement class-aligned multiclass linear-probe fitting and scoring with the declared L2/intercept/L-BFGS settings on selected training features only.
- [x] 4.2 Capture classifier/configuration identities and convergence diagnostics, marking non-finite or unconverged candidates as failed and ineligible for selection.
- [x] 4.3 Verify score shapes/class mapping, deterministic fitting on fixed inputs, exclusive use of sampled training examples, and clear convergence-failure handling.

## 5. R16 — Text initialization and matched random control

- [x] 5.1 Implement CPU float64 full-batch SGD linear heads with the declared loss, bias policy and 200-step budget; initialize text rows from the frozen zero-shot classifier and random rows from a local seeded generator with matched norms.
- [x] 5.2 Emit paired arm configuration, initial/final weights identities, initial predictions, training-loss diagnostics, and validation predictions while sharing sampled examples and all optimization settings.
- [x] 5.3 Verify zero-update text/zero-shot ranking equivalence, matched arm settings and data, reproducibility, no encoder-weight updates, and no leakage of global RNG state.

## 6. R17 — Calibrated zero-shot and linear-probe logit mixing

- [x] 6.1 Implement the declared mixture over class-aligned scores with alpha/beta range and finiteness validation, recording both component classifier identities.
- [x] 6.2 Evaluate the preregistered alpha/beta grid against the validation-selected R15 reference and identify selections that collapse to either endpoint.
- [x] 6.3 Verify alpha zero recovers zero-shot rankings, alpha one recovers LP scores, invalid shapes/parameters fail clearly, and no endpoint result is labeled as a demonstrated hybrid gain.

## 7. Validation selection and freeze handoff

- [x] 7.1 Implement the dataset primary metrics, seed-mean selection and deterministic ties across the full five-seed set; select one shared SGD learning-rate/lambda pair using all seed-arm pairs and exclude incomplete candidates.
- [x] 7.2 Export a canonical validation freeze manifest covering grids, selected settings, k/seeds, sampled IDs, rendered prompts including metadata, and model/preprocessing/feature/split identities; expose its identity validator for R18.
- [x] 7.3 Verify rejection of test-result selection inputs and changed feature/prompt/species/class-order/split/configuration identities; demonstrate that chosen settings do not depend on any test metrics.

## 8. R19 readiness — Paired predictions and portable provenance

- [x] 8.1 Add prediction JSONL/artifact export with stable sample ID, true label, prediction, population/content digests, and portable references for each new few-shot run; verify it reproduces aggregate metrics.
- [x] 8.2 Retain predictions in new zero-shot evaluation outputs with the same score and metric computation, and record the actual run environment without rewriting historical JSONs.
- [x] 8.3 Add a paired-artifact validator and compatibility checks that reject mismatched samples/truth while keeping historical aggregate reporting usable and explicitly reporting missing paired data.

## 9. Integration evidence and teammate handoff

- [x] 9.1 Provide an executable validation-stage example that consumes the feature contract and exports zero-shot, reference probe, matched initialization, and mixture results plus a freeze manifest; clearly label fixture outputs as synthetic.
- [x] 9.2 Run focused method/invariant tests and existing metric tests in the locked environment, then exercise the handoff end to end on deterministic fixtures; run a real validation smoke if a compatible R13 cache is available, otherwise record the exact missing cache/provenance as a pending integration input.
- [x] 9.3 Document setup, public method APIs, input/output examples, validation selection and frozen-run consumption for Khoa/Thông; attach implementation evidence for R09/R14–R17 and keep Week 3 experiment work outside this change.
