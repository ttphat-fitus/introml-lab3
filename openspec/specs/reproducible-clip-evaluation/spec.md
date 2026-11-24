# reproducible-clip-evaluation Specification

## Purpose

Provide a repeatable way to compare zero-shot classification prompts for a fixed CLIP model on public benchmarks, with enough provenance to interpret the results and reproduce the selected experiment.

## Requirements

### Requirement: Evaluation runs record their provenance
Each evaluation run SHALL record the model identifier and immutable revision, dataset identifier and version, evaluated split, prompt-set identifier, random seed, metric definitions, and software environment. The run output SHALL include the measured metrics and the configuration used to produce them. New few-shot runs SHALL additionally record the input feature identity, ordered class mapping, preprocessing identity, training-pool and validation split identities, sampled training IDs, method and optimization settings, and the validation-selection manifest identity where applicable. Referenced relative artifact paths SHALL use a portable representation. Environment metadata SHALL describe the actual process that produced the run.

#### Scenario: A run completes successfully
- **WHEN** an evaluation finishes on a supported benchmark split
- **THEN** the system saves its configuration and metrics together with the model, dataset, prompt, and environment metadata

#### Scenario: A few-shot result is handed to another teammate
- **WHEN** a downstream consumer reads its provenance
- **THEN** it can identify the feature cache, splits, sampled training examples, method settings, and actual execution environment without inferring them from a report or operating-system-specific path

### Requirement: Prompt variants use a leakage-safe comparison protocol
The evaluation workflow SHALL compare a fixed, versioned, paper-aligned prompt baseline with configured prompt variants on the same test examples. Where the paper release provides dataset-specific class names and templates, the project baseline SHALL use those templates with the selected model. If prompts are selected or adjusted using benchmark labels, that selection SHALL use validation data only, and the chosen prompt configuration SHALL be frozen before test evaluation.

#### Scenario: Candidate prompts are selected
- **WHEN** the team compares prompt variants using labeled examples
- **THEN** the workflow uses the validation split for selection and keeps the test split out of prompt selection

#### Scenario: The frozen candidate is evaluated
- **WHEN** the selected prompt configuration is evaluated against the baseline
- **THEN** both configurations use the same model revision, class labels, preprocessing, and test examples

### Requirement: Results are comparable to the project baseline
The evaluation SHALL report top-1 accuracy and macro-F1 for each configured prompt strategy and the metric differences from the paper-aligned project baseline. Paper-reported CLIP results SHALL be identified as external reference values with their model and protocol context, not presented as a reproduced result unless the protocol matches.

#### Scenario: A comparison report is produced
- **WHEN** baseline and prompt-variant results are available
- **THEN** the report presents their metrics and deltas side by side and distinguishes project measurements from paper-reported reference values

### Requirement: Benchmark data has traceable provenance
Each benchmark configuration SHALL identify its public source, version or revision, split definition, and applicable usage terms. The workflow SHALL report a clear error when a configured dataset or split cannot be loaded rather than silently substituting data.

#### Scenario: A benchmark cannot be loaded
- **WHEN** the configured dataset, version, or split is unavailable
- **THEN** the evaluation stops with an error identifying the missing benchmark input

### Requirement: New classification outputs preserve paired per-example predictions
New zero-shot and few-shot classification outputs SHALL preserve stable sample IDs, true labels, and predicted labels in an inline or referenced machine-readable artifact. Its ordering and content identity SHALL be recorded in the aggregate result. Comparison methods SHALL be alignable by sample identity, and incompatible truth labels or sample populations MUST be rejected by the handoff validator. Historical aggregate-only artifacts SHALL remain readable and SHALL be explicitly identified as lacking the paired data needed for paired statistical analysis; missing predictions MUST NOT be reconstructed from a confusion matrix.

#### Scenario: Paired evaluation results are exported
- **WHEN** baseline and adaptation results cover the same evaluation samples
- **THEN** their prediction artifacts can be paired unambiguously and reproduce the aggregate classification metrics

#### Scenario: Historical results are inspected
- **WHEN** a result has metrics and a confusion matrix but no per-example predictions
- **THEN** aggregate reporting remains available while the handoff reports paired statistical analysis as unavailable

### Requirement: Few-shot validation selections are frozen in a content-identified manifest
The workflow SHALL export a validation-selection manifest containing the preregistered grids and selection rule, all required seeds and k values, chosen method settings, model and preprocessing identities, feature and split identities, class order, rendered prompt identity, and sampled training IDs. Its canonical content identity SHALL be recorded. A consumer evaluating a frozen configuration SHALL reject mismatches in those inputs and SHALL not select new settings from test performance. A configuration-selection operation MUST reject test-result artifacts as selection inputs.

#### Scenario: Prompt metadata changes after selection
- **WHEN** a rendered prompt changes because its class metadata changed while the template string stayed the same
- **THEN** the frozen-manifest validation detects the changed prompt identity and rejects reuse as the same frozen configuration

#### Scenario: Test results are passed into selection
- **WHEN** a consumer attempts to select hyperparameters from artifacts identified as the test partition
- **THEN** selection fails before scoring candidates or emitting a new selection manifest
