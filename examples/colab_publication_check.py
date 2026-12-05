"""Run the saved-artifact R29 checks in a fresh Colab CPU runtime.

Upload the prepared lab3-publication.tar.gz to /content first, then execute
with colab exec -s lab3-r29 -f examples/colab_publication_check.py.
No model fitting, dataset download, or GitHub credentials are needed.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

archive = Path("/content/lab3-publication.tar.gz")
root = Path("/content/lab3-publication")
if root.exists():
    raise RuntimeError("Use a new runtime: the publication workspace already exists")
root.mkdir()
with tarfile.open(archive, "r:gz") as source:
    source.extractall(root, filter="data")
manifest = json.loads((root / "snapshot.json").read_text())
for name, digest in manifest["source_sha256"].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Transferred snapshot digest mismatch: {name}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
uv = [sys.executable, "-m", "uv"]
python = Path("/content/lab3-r29-env/bin/python")
subprocess.run([*uv, "venv", "--python", "3.11", str(python.parent.parent)], check=True)
subprocess.run([*uv, "pip", "install", "--python", str(python), *manifest["requirements"]], check=True)
environment = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
evidence = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "execution": "Google Colab CLI fresh CPU runtime",
            "base_revision": manifest["base_revision"], "source_state": manifest["source_state"],
            "snapshot_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "source_sha256": manifest["source_sha256"], "runtime_python": platform.python_version(),
            "runtime_platform": platform.platform(), "scope": "saved-artifact checks; no model retraining",
            "model_or_dataset_downloaded": False, "steps": []}
commands = [["-m", "clip_lab.publication"], ["-m", "clip_lab.results_report", "--check", "reports/final-report.md"],
            ["-m", "unittest", "discover", "-s", "tests", "-p", "test_publication.py", "-v"]]
for args in commands:
    result = subprocess.run([str(python), *args], cwd=root, env=environment, capture_output=True, text=True)
    step = {"command": "python " + " ".join(args), "exit_code": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}
    evidence["steps"].append(step)
    print(json.dumps(step), flush=True)
    if result.returncode:
        break
packages = ["numpy", "PyYAML", "scikit-learn", "scipy", "matplotlib", "pillow"]
code = "import json,platform,importlib.metadata as m; print(json.dumps(dict(python=platform.python_version(),packages={n:m.version(n) for n in " + repr(packages) + "})))"
evidence["environment"] = json.loads(subprocess.check_output([str(python), "-c", code], text=True))
evidence["passed"] = len(evidence["steps"]) == len(commands) and all(r["exit_code"] == 0 for r in evidence["steps"])
Path("/content/r29-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
if not evidence["passed"]:
    raise RuntimeError("R29 checks failed; retrieve /content/r29-evidence.json")
print("R29_ARTIFACT_CHECKS_PASSED; evidence=/content/r29-evidence.json", flush=True)
