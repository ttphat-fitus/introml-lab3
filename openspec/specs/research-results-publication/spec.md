# research-results-publication Specification

## Purpose

Provide traceable research report and presentation outputs from frozen experiment artifacts, with explicit uncertainty, method identity and support-draw provenance.

## Requirements

### Requirement: Publication evidence preserves experiment identities
Published tables and figures SHALL identify dataset, primary metric, method and initialization arm, k, seed population and source artifacts. Five-seed summaries SHALL reject duplicate or missing declared seeds, non-finite scores and incompatible experiment identities. A zero-shot reference SHALL be described as one fixed run rather than five independent runs. Logit mixing SHALL identify its actual zero-shot and linear-probe components.

#### Scenario: Incomplete summary inputs
- **WHEN** a five-seed arm contains a duplicate seed or lacks a declared seed
- **THEN** publication validation fails rather than silently producing a five-seed caption

#### Scenario: Initialization and mixing are presented
- **WHEN** report figures describe text-init, random-init and logit mix
- **THEN** the initialization arms remain separate and the mixture is not labeled as using text-init weights

### Requirement: Discussion distinguishes observations from explanations
The report SHALL trace quantitative statements to frozen outputs, explain non-monotonic Pet performance using the declared shared-arm validation selection and selected optimization settings, and distinguish hypotheses from tested causes. It SHALL preserve negative and inconclusive results, distinguish seed uncertainty from test-image uncertainty, distinguish MPCA from per-image correctness tests, and avoid direct ranking by scores across different datasets. Test observations SHALL NOT trigger new selection or replacement of frozen results.

#### Scenario: More shots reduce a selected score
- **WHEN** text-init performance falls from one shot count to another
- **THEN** the discussion identifies changing selected settings and the shared-arm selection objective without claiming that adding labels causally harms the model

### Requirement: Qualitative evidence declares its support draw
Every published qualitative example SHALL identify its sample, truth, compared predictions and run provenance. Exploratory support draws SHALL be labeled separately from the frozen five-seed study. Assertions about selected images SHALL come from their actual records; visual explanations SHALL be stated as hypotheses unless separately tested.

#### Scenario: An exploratory analysis is included
- **WHEN** species-level results use a seed outside the frozen study
- **THEN** the caption and discussion name that draw and do not present its counts as the five-seed R20 result

### Requirement: Handoff and reproduction claims are verifiable
The report and Phát’s presentation segment SHALL share the same method definitions, evidence and limitations. Reproduction instructions SHALL distinguish checks using saved artifacts from model runs requiring data or compute. Any clean-Colab execution claim SHALL include the executed revision, environment, command and observed outcome; unexecuted external checks SHALL remain pending. Hiếu SHALL receive a coherent R24 source for the R25 conversion without claiming that an unavailable Moodle template was validated.

#### Scenario: Only local evidence is available
- **WHEN** local report checks pass but a clean Colab session has not been executed
- **THEN** local success is reported and the Colab check remains explicitly pending
