# Few-shot feature and classifier API

This guide documents the feature contracts, classifier APIs and frozen-evaluation interfaces used by the few-shot runner. For end-to-end experiments, use the commands in the [README](../README.md).

## Reproduce correctness evidence

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python examples/fewshot_handoff.py --synthetic
```

The example writes to a fresh directory below `outputs/runs/fewshot-handoff/`. An explicit `--output` must be empty. It roundtrips a synthetic feature cache, runs all five seeds and k values with a compact fixture grid and the full 200-update budget, exports paired predictions and validates the freeze manifest. Synthetic scores demonstrate program behavior; they do not measure CLIP or support a research hypothesis. Every result remains labeled `data_kind: synthetic`.

For a benchmark feature cache:

```bash
uv run --locked python -m clip_lab.fewshot.cache \
  --config configs/eval/cifar10.yaml \
  --cache-root data/cache/features-v2 \
  --output data/cache/fewshot-v2/cifar10
uv run --locked python examples/fewshot_handoff.py \
  --features data/cache/fewshot-v2/cifar10/manifest.json \
  --protocol configs/fewshot/protocol-v1.yaml
```

The preparation step reads or creates image-cache `.npy` image caches for `train_pool` and `validation`, builds the protocol's text classifier with the same encoder, and exports the portable selection bundle. It never loads the official test split. Use `configs/eval/oxford_iiit_pet.yaml` and corresponding output paths for Pets. CUB preserves official split membership and uses the frozen `field_guide` starting prompt.

Each image-cache split now has `<split>_manifest.json`, recording dataset/version, ordered classes, model ID/revision, actual image processor settings, library versions and hashes of the three arrays. Cache reads check identities and hashes; a supplied encoder must also match preprocessing. The three-file caches shared before this manifest was added must be regenerated in a new cache root. Normalization and image IDs cannot establish the original processor, so do not add guessed metadata to those vectors. The gallery index is not a training/validation bundle.

## Feature input contract

Import `FeaturePartition`, `FeatureBundle`, `TextClassifier`, `save_feature_bundle` and `load_feature_bundle` from `clip_lab.fewshot`. A partition contains immutable arrays `features: [N,512]`, `targets: [N]` and stable IDs. Valid split names are `train_pool`, `validation`, `test`. Required partitions must support every configured class. Image/text rows must have unit L2 norm within 1e-4 and finite floats. Features and targets are snapshotted into read-only arrays; create a new partition for changed data.

`FeatureBundle(train_pool, validation, text, metadata)` is the selection view and deliberately has no test field. `train_pool` is the complement of validation within official train/trainval. IDs must distinguish official source partitions, e.g. `cifar10:train:00123`; avoid independent row counters that collide. CUB must preserve official image identities and membership from `train_test_split.txt`.

Required metadata example:

```python
metadata = {
    "dataset": "cifar10", "version": "<official archive/version identity>",
    "class_names": ["<canonical class 0>", "<canonical class 1>", "..."],
    "model": {"id": "sentence-transformers/clip-ViT-B-32",
              "revision": "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f"},
    "preprocessing_sha256": "<SHA-256 of canonical processor configuration>",
    "feature_space": "projected_l2_512", "split_seed": 42,
    "validation_fraction": 0.1,
    "source_splits": {"train_pool": "train", "validation": "train", "test": "test"},
    "data_kind": "benchmark",
}
```

Use `clip_lab.fewshot.prompts.starting_text_classifier(dataset_config, model, protocol)` to build the configured text rows with the shared encoder. It records rendered strings and species metadata as well as templates. Generate the processor digest from the actual canonical settings, not a placeholder. Model/revision, class order and feature-space mismatches are errors.

`save_feature_bundle(bundle, directory)` returns `manifest.json` with `train_pool.npz`, `validation.npz` and `text.npz` relative references. Arrays load with `allow_pickle=False`. Identities cover canonical sample order, labels, feature bytes/dtype/shape, text weights, prompt metadata and model/preprocessing settings. Reordering rows preserves semantic identities and sampling. Paths are excluded from semantic hashes so the cache can move between machines. An image-cache manifest can include a separate optional `test` entry: `load_feature_bundle` opens only train_pool, validation and text. The final runner validates test provenance independently.

## Classifier and selection APIs

```python
from clip_lab.fewshot import load_feature_bundle, sample_k_shot
from clip_lab.fewshot.classifiers import fit_linear_probe, fit_sgd, mix_logits
from clip_lab.fewshot.selection import load_protocol, run_validation
from clip_lab.fewshot.artifacts import validate_frozen

bundle = load_feature_bundle("data/cache/fewshot/cifar10/manifest.json")
protocol = load_protocol()
sample = sample_k_shot(bundle.train_pool, bundle.text.class_names, k=4, seed=0)
probe = fit_linear_probe(bundle.train_pool, sample, bundle.text.class_names, c=1.0)
adapted = fit_sgd(bundle.train_pool, sample, bundle.text, initialization="text",
                  learning_rate=0.1, regularization=0.01)
cosines = bundle.validation.features @ bundle.text.weights.T
scores = mix_logits(cosines, probe.scores(bundle.validation.features), alpha=0.5, beta=10)
selection = run_validation(bundle, protocol, "outputs/runs/new-validation-run")
validate_frozen(selection["freeze"], bundle, protocol)
```

Individual parameter values above illustrate APIs, not selected research settings. `run_validation` selects the preregistered grids using every declared seed and one shared SGD setting for text/random arms. The converged probe provides context; the random arm isolates initialization under a finite budget. Classifiers accept frozen arrays and never access or train CLIP encoders. Heads use CPU float64; the example's `--threads` sets thread count for its process.

## Selection and frozen-run contract

Selection writes candidate JSONs and JSONL predictions, `selection.json`, and `freeze.json`. Each classifier record contains settings, sample identity, training/convergence diagnostics and classifier identity. `selected-validation.csv` contains selected seed means and endpoint labels. The freeze contains full protocol, chosen settings, k/seeds, sampled IDs and input identities. `validate_frozen` rejects tampering and changes to features, model, preprocessing, split, class order, prompts/species metadata or grids.

For frozen test evaluation: validate the freeze with the original train/validation bundle and protocol, retrieve `freeze["selected"][str(k)]`, recreate the sampled IDs, and fit the chosen heads with the public APIs. Check test dataset/version, processor, model and class mapping against the same metadata before scoring. The heads can score supplied test features after validation; the selection interface accepts validation only. Test evaluation must write distinctly labeled test outputs and never select from test metrics. Keep frozen settings and original sample IDs when refitting. LP-versus-text differences do not isolate initialization because the optimizer/budget differs.

## Paired prediction contract

Each result references JSONL records such as:

```json
{"sample_id": "cifar10:train:00123", "y_true": 3, "y_pred": 5}
```

Descriptors contain ordered classes, count, content digest, sample-order digest and ID/truth population identity. `write_predictions` verifies aggregate metrics and confusion matrix. `pair_predictions(left, right, left_directory, right_directory)` returns aligned `sample_ids`, `class_names`, `y_true`, `left_predictions` and `right_predictions`, rejecting different content, classes, populations or truth. It aligns by ID even when records are reordered.

Statistical analysis uses these arrays for paired bootstrap and McNemar discordant counts. Preserve dataset/k/seed/method settings, distinguish sample uncertainty from training-seed variation, and record interval/test definitions and RNG seeds. Historical aggregate-only outputs remain readable descriptively; `PairedDataUnavailable` prevents inferring pairs from a confusion matrix.

## Research scope

The [few-shot protocol](../reports/fewshot-protocol.md) defines the experiment. API fixture scores verify implementation behavior; scientific conclusions use the frozen benchmark predictions and paired statistics described in the report.
