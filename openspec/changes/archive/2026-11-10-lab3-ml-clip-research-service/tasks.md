## 1. Member 1 — Paper review and research framing (Week 1)

- [x] 1.1 Create the paper fact sheet with title, authors, arXiv date, ICML 2021 venue, current CORE/ICORE rank, problem, learning setting, method, headline results, datasets, code/weights, and limitations.
- [x] 1.2 Read the paper’s abstract, conclusion, and evaluation sections; write a concise explanation of CLIP’s contrastive image-text training and zero-shot transfer.
- [x] 1.3 Summarize CoOp and CoCoOp as related work, separating learned prompt tuning from this project’s manual prompt strategy.
- [x] 1.4 Facilitate agreement on the hypothesis: task-aware prompts and their embedding ensemble may improve zero-shot classification over the paper-released prompt baseline, with different effects on CIFAR-10 and Oxford-IIIT Pet.
- [x] 1.5 Review the frozen benchmark, prompts, and validation/test protocol with Members 2 and 3 before final test evaluation.

## 2. Member 5 — Repository setup and coordination (Week 1)

- [x] 2.1 Initialize Git and create the documented project structure, Python package metadata, `.gitignore`, and locked environment configuration described in `design.md`.
- [x] 2.2 Write the README with clean-environment setup, dataset/model download notes, baseline and experiment commands, app launch command, and expected output paths.
- [x] 2.3 Create a lightweight task board with owners, relative milestones, one reviewer per workstream, and shared gate dates; update it at each team meeting.
- [x] 2.4 Keep downloaded data, model caches, generated image embeddings, and temporary outputs out of Git while retaining source-pinned configs and compact metrics.

## 3. Member 2 — Data and baseline evaluation (Weeks 1–2)

- [x] 3.1 Add CIFAR-10 and Oxford-IIIT Pet dataset configurations with source, version, class mapping, usage terms, official split, and seeded stratified validation split.
- [x] 3.2 Pin and version the official CLIP paper-release class names and prompt templates for both datasets; record the source repository commit.
- [x] 3.3 Implement the shared `sentence-transformers/clip-ViT-B-32` model wrapper for image/text encoding, preprocessing, normalized embeddings, and class similarity scores.
- [x] 3.4 Implement the evaluation entry point to run the paper-aligned project baseline and save its config, model revision, split metadata, top-1 accuracy, macro-F1, and per-class metrics.
- [x] 3.5 Compare project baseline outputs with the paper’s reported values in a separate reference table and document model/protocol differences rather than treating them as reproduced results.

## 4. Member 3 — Prompt experiments and analysis (Weeks 2–3)

- [x] 4.1 Define a small, versioned bank of task-aware prompt templates for CIFAR-10 and Oxford-IIIT Pet before examining test results.
- [x] 4.2 Add a validation-only selection procedure and prompt-ensemble configuration while keeping the project baseline unchanged.
- [x] 4.3 Run baseline and candidate prompts on validation data, select the configuration according to the agreed metric, and freeze it before test evaluation.
- [x] 4.4 Run the frozen comparison on the same official test examples and report top-1 accuracy, macro-F1, deltas, and per-class outcomes for both datasets.
- [x] 4.5 Interpret positive, neutral, and negative outcomes; document errors and limitations without selecting results based on the test split.

## 5. Member 4 — Local demonstration app (Weeks 3–4)

- [x] 5.1 Implement the local Gradio app using the shared model wrapper and load the model once at app startup.
- [x] 5.2 Add zero-shot image classification for an uploaded image and user-provided candidate labels, with input validation and similarity-score labels.
- [x] 5.3 Build a small documented gallery and model-versioned embedding index that excludes the held-out benchmark test images.
- [x] 5.4 Add text-to-image and image-to-image top-k gallery search with stable result IDs, thumbnails, and relative similarity scores.
- [x] 5.5 Document gallery rebuild and launch steps, including a clear message when the gallery index is missing or incompatible.

## 6. Member 5 — Integration, report, and presentation (Week 4)

- [x] 6.1 Integrate the paper review, experiment configs, frozen baseline, prompt results, and app instructions into the README and report structure.
- [x] 6.2 Produce report-ready metric tables and figures that distinguish project B-32 measurements from original paper reference results.
- [x] 6.3 Assemble the Lab 03 report with problem, method, solution/results, datasets, related work, general workflow, hypothesis, benchmark comparison, and application direction.
- [x] 6.4 Prepare a short presentation/demo flow that shows the research result first and the app as evidence that the evaluated model can power a service.
- [x] 6.5 Run a clean setup walkthrough with one teammate who did not own the implementation and fix any missing README steps before hand-in.

## 7. Whole team — Review gates

- [x] 7.1 At the end of Week 1, approve the hypothesis, dataset sources/splits, paper-aligned prompts, and evaluation metrics before implementing candidate prompt selection.
- [x] 7.2 Before final test evaluation, confirm the selected prompts are frozen using validation data only and the model revision/preprocessing match the baseline.
- [x] 7.3 Before hand-in, jointly review the final report, result provenance, app behavior, and whether all syllabus-note deliverables are present.

### Human review record

- 6.5 and 7.3 marked complete on 10 November 2026 based on the user's confirmation that both reviews were completed and approved.
