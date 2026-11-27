# Few-shot protocol v1

Owner: Trịnh Tấn Phát (R09). Prepared 24 November 2026 before new few-shot selection. Configuration: `configs/fewshot/protocol-v1.yaml`. Independent review: Nguyễn Trung Hiếu. This records the implemented experiment contract; it does not record team approval or a final empirical result.

## Question and hypotheses

Can adaptation preserve CLIP's zero-shot knowledge when only a few labeled examples are available? The CLIP paper documents that a conventional few-shot probe can underperform zero-shot inference and motivates combining the two. The authors also found that a penalty toward zero-shot weights could collapse back to zero-shot ([Section 3.1.5](https://arxiv.org/pdf/2103.00020)).

- **H1:** for k = 1, 2, 4, text-initialized linear heads can improve the primary classification score over random-initialized heads under an identical finite optimization budget. k = 8, 16 completes the learning curve.
- **H2:** a validation-selected mixture can improve the reference few-shot linear probe and recover or exceed the zero-shot endpoint at low shot counts.

Neutral and negative outcomes, including a mixture selecting either endpoint, are reportable. These are project hypotheses, not a claim of a new method relative to the literature. Statistical assessment belongs to R19/R20.

## Data and features

Use k = 1, 2, 4, 8, 16 per class and all five sampling seeds 0, 1, 2, 3, 4. Validation uses the existing stratified 10% holdout, split seed 42. Sample only from its training complement; all methods share the same nested sampled identities for a given seed/k. For CUB, the official train/test membership from `train_test_split.txt` must be honored before making a validation holdout.

All project arms use frozen L2-normalized 512-dimensional projected image features from `sentence-transformers/clip-ViT-B-32@327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`. Text rows use the same revision and class order. The paper's ViT linear probes instead use pre-projection 768-dimensional features ([Appendix A.3](https://arxiv.org/pdf/2103.00020)); our probe is a project baseline, not reproduction of that linear-probe protocol. R05 separately investigates OpenAI zero-shot reproduction.

The earlier zero-shot test results have already been observed. Do not describe these datasets as never inspected. New few-shot settings use validation only; historical test performance is not an input to selection.

## Zero-shot starting prompts

| Dataset | Starting strategy | Validation evidence |
|---|---|---|
| CIFAR-10 | `paper_release_cifar10`, 18 official templates | Baseline top-1 89.90%, above the best custom candidate `thumbnail` at 89.66% |
| Oxford-IIIT Pet | `task_aware_ensemble` | Top-1 86.41%, above paper baseline 84.78%; this is the existing top-1-selected starting prompt, not a newly MPCA-selected prompt |
| CUB-200-2011 | Explicit versioned input required from R12 | No prompt or result is assumed |

The existing selection JSONs named in the config are evidence; their values and historical selections remain unchanged. Freeze actual rendered strings, metadata (including species), class order and text weights in the feature contract. Prompt templates originate in [OpenAI's pinned prompt release](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/data/prompts.md).

## Methods and selection

1. **Zero-shot:** cosine scores against frozen text rows.
2. **Reference linear probe (R15):** L2 logistic regression with intercept, L-BFGS, tolerance 1e-6, at most 5,000 iterations. Select C from [0.001, 0.01, 0.1, 1, 10, 100, 1000]. Failed/nonconverged fits are ineligible.
3. **Initialization study (R16):** CPU float64 full-batch SGD, 200 updates, no momentum. Objective is mean cross-entropy plus lambda/2 times squared weight norm; bias is unregularized. Text rows and seeded random unit rows both start with zero bias. Select one learning-rate/lambda pair shared by the arms from learning rates [0.01, 0.1, 1.0] and lambdas [0, 0.001, 0.01, 0.1]. A converged convex fit can erase initialization differences; gains over L-BFGS alone cannot establish an initialization effect.
4. **Mixture (R17):** `z = (1-alpha) * beta * cosine + alpha * reference_lp_logits`. After choosing the probe C, select alpha from [0, 0.25, 0.5, 0.75, 1] and beta from [1, 10, 100]. alpha=0 recovers zero-shot; alpha=1 recovers the probe. Report endpoint collapse explicitly.

For each dataset/k, select the unweighted mean primary validation metric over all five seeds. Initialization settings use all ten seed-arm pairs. Ties use mean macro-F1, then the listed outer-to-inner grid order. Failed or missing seeds invalidate a candidate; never select seeds. Primary metrics are CIFAR-10 top-1, Pets mean per-class accuracy and CUB top-1. Report top-1, mean per-class accuracy, macro-F1 and per-class outcomes for every method.

## Freeze and handoff

R13 supplies a content-identified feature bundle with stable sample IDs, targets, class mapping, model/preprocessing hashes and disjoint eligible training/validation partitions. The selection API does not load test arrays. The freeze manifest contains full protocol/grid identities, chosen settings, all seeds/k, sampled training IDs and input identities. R18 validates this manifest before future frozen evaluation. Export paired `sample_id`, `y_true`, `y_pred` records with digests for R19; confusion matrices alone cannot recover paired outcomes.

Week 2 verifies method behavior with deterministic fixtures and, when R13 provides a compatible cache, a real validation smoke. Fixture scores are synthetic and cannot substantiate H1/H2. Full official-test comparisons, uncertainty, ablations and Results & Discussion remain R20/R21/R24. Small validation sets and repeated grid selection remain limitations to report.
