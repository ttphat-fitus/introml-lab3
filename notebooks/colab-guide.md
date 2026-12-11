# Running experiments on Google Colab

Notebook: [colab_setup.ipynb](colab_setup.ipynb). This guide distinguishes verification of saved artifacts from running model inference.

## Preparation

1. Open the notebook from GitHub or upload the notebook file to Colab.
2. Set the source revision in the configuration cell. For assessment, use the revision supplied with the submission rather than a historical development branch.
3. If repository access requires authentication, store a read-only token in Colab Secrets as `GITHUB_TOKEN` and enable notebook access. Keep credentials out of source and outputs.
4. Select a compatible GPU for image encoding. Saved-artifact verification requires neither a GPU nor dataset downloads.
5. Configure data and output paths before execution. Keep new results separate from the frozen reference artifacts.

## Verification workflows

**Saved artifacts:** install the supported Python 3.11 environment described in the root README, then run the publication validator and artifact checks. These commands read archived predictions; they do not measure model performance again.

**Model execution:** the notebook checks the device, loads the pinned checkpoint, evaluates the CIFAR-10 validation baseline and compares it with the reference output. This checks baseline portability rather than reproducing the complete few-shot grid. The Kaggle notebooks describe main-grid and ablation execution.

## Environment

The supported package environment uses Python 3.11 and `uv.lock`. Hosted notebook installation may use the runtime's Python and PyTorch with `--ignore-requires-python`. Record this deviation; it is not equivalent to the locked environment. Use the notebook's isolated Python 3.11 installation when matching dependency versions. Do not assume a particular default Colab Python version.

## Storage and troubleshooting

- Dataset storage on Drive can avoid repeated downloads. Keep model caches on the runtime disk to avoid interrupted writes to Drive.
- Export results or copy them to a separate Drive directory before ending the session.
- If the Oxford host is unavailable, consult the sources and checksums in the [dataset guide](../data/README.md).
- Use a fresh output directory for incompatible cache or freeze identities. Do not modify provenance metadata or delete reference evidence to resume a run.
- If model or Gradio imports fail after installation, restart the runtime and execute the preparation cells in order.
- Clear outputs containing credentials or personal paths before sharing notebooks.
