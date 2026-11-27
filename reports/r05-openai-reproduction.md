# R05 — CIFAR-10 zero-shot reproduction with openai/CLIP

Owner: Lại Minh Thông. Reviewer: Trịnh Tấn Phát. Run: 28 November 2026 (`cifar10_test_r05_openai_reproduction_20261127T184014Z`). Result file: [`outputs/metrics/cifar10/r05_openai_reproduction_test_20261127T184014Z.json`](../outputs/metrics/cifar10/r05_openai_reproduction_test_20261127T184014Z.json).

## Question

The project's zero-shot CIFAR-10 baseline (89.82% top-1, `sentence-transformers/clip-ViT-B-32`, 18 paper-release templates) is 1.48 points below the paper's ViT-B/32 zero-shot figure (91.3%, arXiv Table 11). Does the gap come from the project's pipeline — the Sentence Transformers checkpoint or the Hugging Face image processor — or does OpenAI's own released model and code show the same gap?

## Setup

Every arm uses the same 10,000 official CIFAR-10 test images in the same order (`load_benchmark`, IDs `cifar10:test:NNNNN`), the same 10 class names, and prompt ensembling as in the paper (each prompt embedding L2-normalized, averaged per class, renormalized; cosine similarity, argmax). Two factors are crossed:

| Factor | Level `openai` | Level `st` / `hf` |
|---|---|---|
| Image and text weights | `openai/CLIP` package at commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`, `clip.load("ViT-B/32", jit=False)`; weights file SHA-256 `40d36571…950af`, verified by `clip.load` | `sentence-transformers/clip-ViT-B-32@327ab672…` (the project checkpoint) |
| Image preprocessing | OpenAI `_transform`: torchvision `Resize(224, bicubic)` → `CenterCrop(224)` → normalize | Hugging Face `CLIPImageProcessor` used by `clip-eval` |

Each of the four image arms is scored with two prompt sets: the 18 paper-release CIFAR-10 templates (pinned in `configs/prompts/cifar10.yaml` from the same OpenAI commit) and the single default prompt `a photo of a {}.`. `openai_official` (OpenAI weights + OpenAI preprocessing + 18 templates) is the reproduction of the released recipe; `project_pipeline` is the existing `clip-eval` path. Before scoring, the run checked on 64 real test images that the `project_pipeline` arm equals `ClipModel.encode_images` (max abs embedding difference 1.2e-7).

Inference was fp32 on CPU (Windows, PyTorch 2.15.0, 12 threads), batch size 64. Nothing was selected from these results: all arms and prompt sets were fixed before the run, so using the already-observed official test split does not feed back into any project choice.

## Results

| Arm | Weights | Preprocessing | Prompts | Top-1 | Macro-F1 | Δ vs paper (91.3%) |
|---|---|---|---|---:|---:|---:|
| `openai_official` | OpenAI | OpenAI | 18 templates | **89.83%** | 89.81% | −1.47 pp |
| `openai_weights_hf_preprocessing` | OpenAI | HF | 18 templates | 89.82% | 89.80% | −1.48 pp |
| `st_weights_openai_preprocessing` | ST | OpenAI | 18 templates | 89.83% | 89.81% | −1.47 pp |
| `project_pipeline` | ST | HF | 18 templates | **89.82%** | 89.80% | −1.48 pp |
| `openai_official__single_prompt` | OpenAI | OpenAI | `a photo of a {}.` | 88.30% | 88.24% | −3.00 pp |
| `project_pipeline__single_prompt` | ST | HF | `a photo of a {}.` | 88.33% | 88.26% | −2.97 pp |

CIFAR-10 test is balanced (1,000 images per class), so mean per-class accuracy equals top-1 in every arm. `project_pipeline` reproduces the historical project result exactly (89.82%, run `cifar10_final_test_20261120T174904Z`).

### Attribution

Paired against `openai_official` on the same 10,000 images (exact two-sided McNemar test on discordant pairs):

| Compared arm | Prediction agreement | Only official correct | Only other correct | Δ top-1 | McNemar p |
|---|---:|---:|---:|---:|---:|
| `st_weights_openai_preprocessing` (weights only) | 100.00% | 0 | 0 | 0.00 pp | 1.0 |
| `openai_weights_hf_preprocessing` (preprocessing only) | 99.98% | 1 | 0 | −0.01 pp | 1.0 |
| `project_pipeline` (both) | 99.98% | 1 | 0 | −0.01 pp | 1.0 |
| `openai_official__single_prompt` (prompts only) | 96.47% | 215 | 62 | −1.53 pp | 6.1 × 10⁻²¹ |

- **Weights:** the two checkpoints are numerically the same model. For identical pixel inputs, the minimum image-embedding cosine between them is 0.9999996, the minimum class text-embedding cosine is 0.9999998, and all 10,000 predictions agree.
- **Preprocessing:** the two pipelines' normalized pixel tensors differ by at most 0.030 (mean absolute difference 1.0 × 10⁻⁵), which changes 2 of 10,000 predictions; only one of them changes from correct to incorrect.
- **Prompts:** prompt ensembling is the only factor with a measurable effect: +1.53 pp over the single default prompt, consistent in direction with the paper's prompt-ensembling result (Section 3.1.4). The largest per-class gains are frog (71.6% → 81.6%), deer (76.9% → 82.4%) and airplane (88.9% → 91.5%); five classes lose 0.4–1.6 points, most of all dog (89.0% → 87.4%).

The most frequent errors of `openai_official` are deer → horse (121), cat → dog (80), dog → cat (63), frog → cat (62) and automobile → truck (52), matching the project's earlier error analysis.

## Conclusion

The 1.48-point CIFAR-10 gap is **not** caused by the project's pipeline. OpenAI's own released ViT-B/32 weights, preprocessing and published CIFAR-10 prompts give 89.83%, within 0.01 pp of the project baseline and 1.47 pp below the paper's 91.3%. The Sentence Transformers checkpoint and the Hugging Face processor are faithful to the official release for this evaluation. The remaining gap lies between the publicly released model and recipe and the number reported in the paper; this run cannot identify its source, because the paper's exact evaluation code is not public.

For the report: the project's CIFAR-10 zero-shot baseline can be described as a successful reproduction of the released CLIP ViT-B/32 recipe, with the paper's 91.3% kept as an external reference that the released recipe does not reach in this setup.

## Limitations

- Only fp32 CPU inference was run. On a GPU, `clip.load` runs the model in fp16; that setting was not tested and could shift results slightly.
- One deterministic run on one machine. The McNemar values describe paired test-set differences between fixed arms; the formal statistics protocol (bootstrap intervals, multiple comparisons) belongs to R19.
- The paper's other evaluation details (exact class-name strings, image decoding and resizing code, numeric precision) are not published, so hypotheses about the remaining 1.47 pp remain untested.
- Scope is CIFAR-10 only, as assigned. The module accepts any `configs/eval/*.yaml`, so Oxford-IIIT Pet can be checked the same way.

## Reproduce

`openai/CLIP` is deliberately not added to `uv.lock`; it is attached only for this run:

```bash
uv sync --locked
uv run --locked --with "clip @ git+https://github.com/openai/CLIP@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6" \
  python -m clip_lab.openai_reproduction --config configs/eval/cifar10.yaml
# quick check on 128 images, written under outputs/runs/r05-smoke/:
#   ... python -m clip_lab.openai_reproduction --config configs/eval/cifar10.yaml --limit 128
```

On Windows with a non-ASCII user path, Python 3.11 cannot read uv's editable `.pth` files. Install the package into `.venv` with `uv pip install --python .venv/Scripts/python.exe "clip @ git+…"` and run `.venv/Scripts/python.exe -m clip_lab.openai_reproduction …` with `PYTHONPATH=src` and `PYTHONUTF8=1`. The full CPU run took about 7,000 s for 4 × 10,000 image encodings; a GPU runtime is much faster.

Artifacts: the result JSON records dataset/split identity, both model identities, both preprocessing configurations, prompts, per-arm metrics with per-class recall and confusion matrices, all diagnostics and the environment. Four `*.predictions.jsonl` sidecars (one per 18-template arm) hold per-image `sample_id`, `y_true` and `y_pred` for R19's paired analysis.
