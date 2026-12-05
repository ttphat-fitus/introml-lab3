"""Package the current saved-artifact snapshot for examples/colab_publication_check.py.

Run from the repository root with the project Python environment. The output
contains code, frozen result metadata and two-model prediction evidence, with
no dataset, model weights, .git directory, authentication files or tokens.
"""
import argparse
import hashlib
import importlib.metadata
import io
import json
import subprocess
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/tmp/lab3-publication.tar.gz"))
    args = parser.parse_args()
    files = set(Path("src").rglob("*.py"))
    files.update(map(Path, ["reports/final-report.md", "tests/test_publication.py", "pyproject.toml", "uv.lock",
                           "examples/colab_publication_check.py", "examples/package_publication.py"]))
    base = Path("outputs/metrics/fewshot")
    files.update(base.glob("*.csv"))
    files.add(base / "fewshot-stats-config.json")
    for dataset in ("cifar10", "oxford_iiit_pet", "cub200"):
        files.update((base / dataset / "selection").glob("*.json"))
        files.update((base / dataset / "test").glob("*.json"))
    files.update((base / "cub200/test").glob("*k16_s0.predictions.jsonl"))
    files.update(map(Path, ["outputs/metrics/ablation/ablation-summary.csv", "outputs/metrics/ablation/ablation-config.json",
                           "outputs/metrics/cub200/per_class_comparison_200.csv",
                           "outputs/metrics/publication/pet-selection-diagnostic.json",
                           "outputs/metrics/publication/cub200-examples.json"]))
    files = sorted(p for p in files if "__pycache__" not in p.parts)
    manifest = {"base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "source_state": "working-tree snapshot; no GitHub credentials included",
                "source_sha256": {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                "requirements": [f"{p}=={importlib.metadata.version(p)}" for p in
                                 ("numpy", "PyYAML", "scikit-learn", "scipy", "matplotlib", "pillow")]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w:gz") as archive:
        for p in files:
            archive.add(p, arcname=p.as_posix())
        payload = json.dumps(manifest, indent=2).encode()
        header = tarfile.TarInfo("snapshot.json")
        header.size = len(payload)
        archive.addfile(header, io.BytesIO(payload))
    print(args.output)


if __name__ == "__main__":
    main()
