# fewshot-clip-adaptation Specification

## Purpose

Provide controlled few-shot adaptation of a frozen CLIP encoder with reproducible sampling, comparable classifier variants, and validation-only selection before any final test evaluation.

## Requirements

### Requirement: Few-shot inputs identify a common frozen feature space
The workflow SHALL accept training-pool and validation features with stable sample IDs, targets, ordered class names, model revision, preprocessing identity, feature-space identity, and split provenance. The classifier variants in one comparison SHALL use the same normalized 512-dimensional projected image embeddings. Text classifier rows SHALL follow the same class order. Inputs with overlapping sample identities, non-finite features, inconsistent dimensions, duplicate identities, or incompatible provenance MUST fail before fitting. Validation requires support for every configured class. Test partitions MUST NOT be required or consumed during fitting or configuration selection.

#### Scenario: Incompatible cache is supplied
- **WHEN** an image cache uses pre-projection features or a different model revision from the text classifier
- **THEN** fitting fails with an error describing the mismatch rather than silently adapting or combining incompatible features

#### Scenario: Training and validation overlap
- **WHEN** a sample identity is present in both the eligible training pool and validation partition
- **THEN** selection is rejected before any classifier is fitted

### Requirement: K-shot samples are deterministic and nested
The workflow SHALL support k values 1, 2, 4, 8, and 16 and seeds 0, 1, 2, 3, and 4. For each seed, it SHALL sample exactly k distinct eligible training examples per configured class without replacement. Smaller k selections SHALL be prefixes of the same per-class randomized ordering used at larger k. Each comparison method SHALL use identical selected IDs for a given seed and k. Sampling SHALL be independent of cache row order and SHALL fail if any class has fewer eligible samples than requested.

#### Scenario: Cache rows are reordered
- **WHEN** the same eligible IDs and labels are supplied in a different row order with unchanged k and seed
- **THEN** the selected sample identities remain identical

#### Scenario: A class has insufficient examples
- **WHEN** a 16-shot run is requested for a class with only 15 eligible training examples
- **THEN** sampling reports that class and its available count without replacement sampling or a smaller effective k

### Requirement: Linear probes use only the selected training examples
The workflow SHALL fit a regularized multiclass linear-probe reference using only the sampled frozen image features and their labels. It SHALL expose reproducible class-aligned scores and record solver configuration, regularization, convergence status, selected sample identities, and training seed. Validation examples SHALL be used for selection only, and test examples SHALL be excluded from fitting and selection. A failed or unconverged fit MUST NOT be silently accepted as a successful candidate.

#### Scenario: Reference classifier completes
- **WHEN** the linear probe converges on the selected training examples
- **THEN** its scores use the declared class order and its artifact records the training configuration and sampled identities

### Requirement: Text initialization is compared with a matched optimization control
The workflow SHALL provide text-initialized and random-initialized classifiers over the common frozen feature space. Both SHALL use identical sampled examples, bias policy, objective, optimizer, update count, learning rate, regularization, and precision within each paired comparison. Only initialization SHALL differ. The initial text classifier SHALL produce the zero-shot ranking before updates. The workflow SHALL record initial and final classifier identities and training diagnostics and SHALL support reporting a neutral or negative outcome without replacing the selected comparison based on test results.

#### Scenario: Text-initialized classifier has not been updated
- **WHEN** the text classifier is evaluated at initialization
- **THEN** its ranking matches the frozen zero-shot classifier on the same normalized features

#### Scenario: Initialization arms are compared
- **WHEN** text and random initialization results are emitted for a seed and k
- **THEN** the artifacts identify the same training data and optimization settings and record their different initialization identities

### Requirement: Logit mixing records both endpoints and score calibration
The workflow SHALL combine a frozen zero-shot classifier and a fitted reference linear probe using a declared mixing weight and positive zero-shot scale. A zero mixing weight SHALL recover zero-shot rankings; a unit mixing weight SHALL recover the linear-probe scores. Mixing weights and scales SHALL be chosen only from a preregistered grid using validation metrics. The output SHALL record both parameters and the component classifier identities. A selected endpoint SHALL be reported as an endpoint outcome rather than evidence of a hybrid improvement.

#### Scenario: An endpoint is selected
- **WHEN** validation selects a mixing weight of zero
- **THEN** the recorded method is identified as collapsing to the zero-shot endpoint and its predictions match that endpoint

### Requirement: Configuration selection pools the declared seeds without selecting seeds
The workflow SHALL evaluate the complete declared seed set for each dataset, k, and candidate configuration and choose configurations using the unweighted mean validation primary metric across those seeds. CIFAR-10 and CUB-200-2011 SHALL use top-1 accuracy as primary; Oxford-IIIT Pet SHALL use mean per-class accuracy. All runs SHALL also report top-1 accuracy, mean per-class accuracy, and macro-F1. Ties SHALL be resolved by mean macro-F1 and then the declared canonical configuration order. The initialization comparison SHALL select one shared optimization configuration for both arms, using the mean validation metric across all seed-arm pairs. Missing or failed seed results MUST make that candidate ineligible; seeds MUST NOT be selected or omitted to improve the reported score.

#### Scenario: One seed fails
- **WHEN** a candidate has results for four of the five required seeds
- **THEN** it is marked incomplete and cannot become the selected configuration

#### Scenario: Validation methods are compared
- **WHEN** selection results are reported
- **THEN** they include the zero-shot endpoint, converged linear-probe reference, matched initialization arms, and selected logit mixture, and are explicitly identified as validation results
