# reproducible-clip-evaluation Specification

## Purpose

Provide a repeatable way to compare zero-shot classification prompts for a fixed CLIP model on public benchmarks, with enough provenance to interpret the results and reproduce the selected experiment.

## Requirements

### Requirement: Evaluation runs record their provenance
Each evaluation run SHALL record the model identifier and immutable revision, dataset identifier and version, evaluated split, prompt-set identifier, random seed, metric definitions, and software environment. The run output SHALL include the measured metrics and the configuration used to produce them.

#### Scenario: A run completes successfully
- **WHEN** an evaluation finishes on a supported benchmark split
- **THEN** the system saves its configuration and metrics together with the model, dataset, prompt, and environment metadata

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
