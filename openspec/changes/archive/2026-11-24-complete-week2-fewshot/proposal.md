## Why

Phát's overdue R09 and Week 2 tasks R14–R17 are the missing method layer for the team's new few-shot direction. The current repository runs zero-shot prompt comparisons, while its outputs discard the per-example predictions needed for paired statistical evaluation in R19.

## What Changes

- Complete R09 with a versioned few-shot protocol covering hypotheses, feature space, sampling seeds, optimization controls, validation selection, logit mixing, metrics, and limitations.
- Implement R14: deterministic, nested k-shot sampling for k = 1, 2, 4, 8, 16 and five seeds, strictly inside the training pool left after validation exclusion.
- Implement R15: a regularized linear-probe reference over frozen normalized 512-dimensional CLIP image embeddings.
- Implement R16: text-initialized adaptation with a random-initialized control using identical training budgets and hyperparameters, making the initialization hypothesis testable.
- Implement R17: validation-selected mixing of scaled zero-shot logits and linear-probe logits, with explicit endpoint behavior and calibration parameters.
- Define the feature-cache, runner, freeze-manifest, and per-example prediction contracts needed for Khoa's R13/R18 and Thông's R19. Supply validation handoff APIs and meaningful correctness checks without taking over their full implementations.
- Persist sample identities, targets, and paired predictions in new evaluation outputs; retain compatibility with aggregate-only historical artifacts.

## Capabilities

### New Capabilities

- `fewshot-clip-adaptation`: Deterministic sampling, frozen-feature linear probes, controlled text initialization, calibrated logit mixing, and validation-only configuration selection.

### Modified Capabilities

- `reproducible-clip-evaluation`: Extend run provenance with paired per-example predictions, feature/split/configuration identities, and an immutable validation-selection manifest suitable for few-shot handoff.

## Impact

- Add focused modules under `src/clip_lab/` for few-shot input contracts, sampling, classifier fitting, selection, and prediction artifacts; integrate shared output handling in `evaluate.py` where necessary.
- Add `configs/fewshot/`, `reports/fewshot-protocol.md`, technical handoff documentation, and focused tests. Update README and the relevant project-board entries based on actual evidence.
- Reuse NumPy, scikit-learn, and PyTorch from the locked environment. The CLIP encoders remain frozen; the Gradio app and published historical metrics retain their behavior.
- R13 cache extraction and R18's user-facing CLI remain Khoa's workstreams; R19 statistics remains Thông's. Their technical input/output interfaces are part of this change.
- The complete official-test sweep, significance claims, ablations, Results & Discussion, slides, and submission belong to Week 3 (R20–R30). This change delivers validation-stage methods and their technical handoff.
