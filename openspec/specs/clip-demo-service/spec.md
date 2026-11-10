# clip-demo-service Specification

## Purpose

Give the team a small local application that demonstrates the evaluated CLIP model's zero-shot classification and shared image-text embedding capabilities using a documented image gallery.

## Requirements

### Requirement: Users can classify an image with text labels
The application SHALL accept an image and a non-empty list of candidate labels or descriptions, then return the candidates ranked by CLIP similarity with their scores.

#### Scenario: Classification returns ranked candidates
- **WHEN** a user submits a supported image and candidate labels
- **THEN** the application displays the labels ordered by similarity score and includes the corresponding scores

#### Scenario: Classification input is invalid
- **WHEN** the image cannot be decoded or the candidate list is empty
- **THEN** the application reports which input needs correction and does not return a misleading prediction

### Requirement: Users can search a documented image gallery across modalities
The application SHALL support text-to-image and image-to-image search over a configured gallery and return the top-k matching gallery items with their identifiers and similarity scores.

#### Scenario: A text query searches the gallery
- **WHEN** a user submits a non-empty text query and a valid top-k value
- **THEN** the application returns up to k gallery images ordered by image-text similarity

#### Scenario: An image query searches the gallery
- **WHEN** a user submits a supported image and a valid top-k value
- **THEN** the application returns up to k gallery images ordered by image-image similarity

#### Scenario: The gallery is unavailable
- **WHEN** the gallery index is missing, empty, or incompatible with the selected model revision
- **THEN** the application reports that search is unavailable and identifies the gallery configuration that must be repaired

### Requirement: Similarity scores are described accurately
The application SHALL label returned values as similarity scores and SHALL NOT describe them as calibrated probabilities or guarantees of correctness.

#### Scenario: A user views a classification or search result
- **WHEN** the application displays a score
- **THEN** it identifies the value as a model similarity score
