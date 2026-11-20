## Context

The workspace currently contains only the OpenSpec configuration and is not yet a Git repository. The course has no formal project syllabus, so the design should stay small enough for five students while still producing evidence for the paper review, research hypothesis, benchmark, and demo. See `proposal.md` for motivation and `specs/` for observable behavior.

The selected paper is Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” published in ICML 2021 (PMLR 139, pp. 8748–8763). ICML is listed as A* in the current CORE/ICORE conference ranking. The team’s operational model is `sentence-transformers/clip-ViT-B-32`; its results must be labeled as the selected B-32 checkpoint, not as an exact reproduction of every model and result in the paper.

## Goals / Non-Goals

**Goals:**

- Make it straightforward for every member to install the same environment and regenerate benchmark results.
- Test the hypothesis that a small, task-aware prompt set and embedding ensemble can improve zero-shot top-1 accuracy and macro-F1 over paper-released prompts, with gains varying between general and fine-grained image classes.
- Provide a local demo that uses the same model wrapper for zero-shot classification and semantic image search.
- Keep the final report clear about data splits, checkpoint, prompt selection, comparison limits, and negative or mixed results.

**Non-Goals:**

- Re-train CLIP or recreate its original 400-million image-text pretraining set.
- Claim an exact reproduction of the paper’s reported results from the B-32 Sentence Transformers checkpoint.
- Fine-tune model weights or implement learned prompt methods such as CoOp in the initial experiment; these are related work and possible follow-up directions.
- Host a public production service or store user-uploaded images.

## Decisions

### Repository and execution layout

Use Python 3.11 with a `pyproject.toml` and committed `uv.lock` so package versions are resolved once and shared. Install Sentence Transformers with image support and a compatible PyTorch build. Keep the runnable evaluation path in importable modules and CLI commands; notebooks may be used for exploration but are not the source of final metrics.

Suggested layout:

```text
README.md
pyproject.toml                 # dependencies and CLI entry points
uv.lock
configs/eval/                  # benchmark and prompt-set configuration
data/README.md                 # dataset sources, terms, and local setup
reports/paper-review.md        # paper card, related work, proposed hypothesis
reports/final-report.md
src/clip_lab/
  datasets.py
  model.py
  prompts.py
  evaluate.py
  gallery.py
app.py                          # local Gradio demo
outputs/metrics/               # small JSON/CSV summaries
outputs/figures/               # report-ready charts
```

Ignore downloaded datasets, model caches, generated galleries/embeddings, temporary files, and environment directories in Git. Commit configs and compact result tables/metrics, not full datasets or model weights. Record source and usage terms for all benchmark and gallery data.

### Research question and benchmark protocol

Use CIFAR-10 as the general-object benchmark and Oxford-IIIT Pet as the fine-grained benchmark. Both appear in the CLIP paper’s evaluation suite and have manageable public datasets. Preserve CIFAR-10’s official test set; create a seeded, stratified validation split from its training data. Preserve Oxford-IIIT Pet’s official test split and create a seeded, stratified validation split from its official trainval data. Only validation labels may be used to select a prompt set; freeze the final configuration before evaluating the test splits.

The paper-aligned project baseline SHALL load the dataset-specific class names and prompt templates from the official OpenAI CLIP paper-release prompt file where available. Pin the source repository revision and keep a versioned local copy so the baseline cannot shift when upstream changes. Apply this prompt strategy to the requested Sentence Transformers checkpoint. Keep the paper’s published results in a separate reference table with its model and protocol noted.

Test a small, predeclared set of task-aware natural-language templates and a prompt ensemble. Use the same class names, image preprocessing, and text/image similarity path for baseline and candidates. Build each class representation by normalizing its text embeddings, averaging the configured prompts, and normalizing the result. Report top-1 accuracy and macro-F1, plus per-class results; optionally include inference time and paired bootstrap intervals if time permits. A finding that prompting does not help is a valid result.

Related work should include CoOp and CoCoOp to contrast hand-written prompt ensembles with learned/static and image-conditional prompts. The experiment remains zero-shot and does not implement those training methods. Include relevant methods, dataset provenance, and the chosen comparison in the paper review before starting prompt selection.

### Shared model and demo

Wrap model loading, image/text encoding, preprocessing, and similarity calculations in one reusable module. The evaluation CLI and the local Gradio app must call that shared wrapper so behavior cannot drift between benchmark and demo. Load the model once per app process. The app accepts an uploaded image and candidate labels for zero-shot classification, and supports text-to-image or image-to-image search over a small indexed gallery.

Build the gallery from a documented local dataset subset or another clearly sourced public image set, separate from the held-out benchmark test splits. Store a manifest with stable item IDs, labels, source, and the model revision used for its embeddings. Rebuild the index when the model revision or preprocessing changes. Display similarity scores as relative scores, not calibrated probabilities.

### Decisions considered

- **Train CLIP from scratch vs. reuse a checkpoint:** reuse the selected B-32 checkpoint because paper-scale training is far beyond the course budget and would make comparison impractical.
- **Learned prompt tuning vs. manual prompt experiments:** start with manual templates and embedding ensembling to keep the hypothesis, validation protocol, and compute requirements understandable; treat CoOp/CoCoOp as related work or a stretch goal.
- **Many benchmarks vs. two contrasting benchmarks:** choose CIFAR-10 and Oxford-IIIT Pet to keep the experiment finishable while covering general and fine-grained recognition; add another dataset only if the core protocol is complete.
- **Separate service model implementation vs. shared wrapper:** share the wrapper to keep preprocessing and embeddings consistent between evaluation and demo.
- **Full web stack vs. local demo framework:** use one local Gradio app to avoid spending the project budget on frontend/backend infrastructure.

## Risks / Trade-offs

- **[Prompt gains may be absent or inconsistent]** → Treat the hypothesis as testable, publish all predeclared comparisons, and analyze per-dataset/per-class outcomes rather than tuning on test data.
- **[Prompt release or model protocol differs from paper numbers]** → Pin source artifacts and report paper values separately; compare custom prompts with the selected checkpoint’s project baseline.
- **[Dataset label names or split conventions are mishandled]** → Use one canonical class-label mapping per dataset, save split counts/indices, and review them before running the final test evaluation.
- **[CPU inference is slow]** → Cache text embeddings, batch images, and start with the official test sets; use a documented subset only for development runs, never silently as the final benchmark.
- **[Gallery images or datasets have redistribution limits]** → Download to local ignored data directories, record source and terms, and avoid committing images unless their license permits it.
- **[Similarity scores are mistaken for confidence]** → Label them as similarities in both the interface and report.

## Migration Plan

1. Initialize Git and add the package layout, dependency lock, ignore rules, and repository README.
2. Add the paper card, source-pinned prompt baseline, dataset configurations, and frozen split-generation procedure.
3. Run the paper-aligned project baseline and review metrics before selecting any custom prompts.
4. Freeze validation-selected prompt settings, run final test evaluations, and save compact results.
5. Build and demonstrate the local app using the shared model wrapper and a separate documented gallery.
6. Complete report/presentation artifacts and verify that a teammate can follow the README from a clean environment.

There is no existing product state to migrate or production deployment to roll back. If the demo or experiments need to be reverted, remove generated local data/indexes and return to the last committed source revision; source-controlled configs and reports remain reviewable.

## References

- [CLIP paper, ICML 2021 (PMLR)](https://proceedings.mlr.press/v139/radford21a.html)
- [ICML entry in CORE/ICORE conference rankings](https://portal.core.edu.au/conf-ranks/1121/)
- [Official CLIP paper-release class names and prompts](https://github.com/openai/CLIP/blob/main/data/prompts.md)
- [Selected Sentence Transformers model](https://huggingface.co/sentence-transformers/clip-ViT-B-32)
- [Sentence Transformers image-search documentation](https://sbert.net/examples/sentence_transformer/applications/image-search/README.html)
- [CoOp paper](https://arxiv.org/abs/2109.01134)
- [CoCoOp paper, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_Conditional_Prompt_Learning_for_Vision-Language_Models_CVPR_2022_paper.html)
