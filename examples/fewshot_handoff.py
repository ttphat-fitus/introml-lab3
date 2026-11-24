"""Exercise the Week 2 public API on an R13 cache or explicit synthetic inputs."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from clip_lab.config import ConfigurationError
from clip_lab.fewshot.artifacts import environment, validate_frozen
from clip_lab.fewshot.contracts import load_feature_bundle, save_feature_bundle
from clip_lab.fewshot.fixtures import synthetic_bundle, synthetic_protocol
from clip_lab.fewshot.selection import METRICS, load_protocol, run_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--features", help="R13 feature manifest JSON")
    mode.add_argument("--synthetic", action="store_true", help="Synthetic correctness evidence, not benchmark evaluation")
    parser.add_argument("--protocol", help="Default: configs/fewshot/protocol-v1.yaml; not used in synthetic mode")
    parser.add_argument("--output", default=f"outputs/runs/fewshot-handoff/{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}")
    parser.add_argument("--threads", type=int, default=1, help="CPU head-fitting threads in this process")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.synthetic and args.protocol:
        parser.error("Synthetic mode has its own labeled fixture protocol; do not pass --protocol")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error("--output must be empty; use a new directory to preserve run evidence")
    torch.set_num_threads(args.threads)
    try:
        if args.synthetic:
            bundle, protocol = synthetic_bundle(), synthetic_protocol()
            manifest_path = save_feature_bundle(bundle, output / "inputs")
            bundle = load_feature_bundle(manifest_path)
            print("SYNTHETIC FIXTURE: correctness evidence only; these scores are not benchmark measurements.")
        else:
            manifest_path = Path(args.features)
            bundle = load_feature_bundle(manifest_path)
            protocol = load_protocol(args.protocol or "configs/fewshot/protocol-v1.yaml")
        result = run_validation(bundle, protocol, output / "results")
        validate_frozen(result["freeze"], bundle, protocol)
        summary_path = output / "selected-validation.csv"
        with summary_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["data_kind", "dataset", "split", "k", "method", *METRICS, "endpoint"])
            for k, group in result["by_k"].items():
                selected = group["selected"]
                methods = {"zero_shot": result["zero_shot"]["metrics"],
                           "linear_probe": selected["linear_probe"]["metrics"],
                           **selected["initialization"]["arm_metrics"],
                           "logit_mix": selected["logit_mix"]["metrics"]}
                for method, metrics in methods.items():
                    writer.writerow([result["data_kind"], result["dataset"], "validation", k, method,
                                     *[metrics[key] for key in METRICS],
                                     selected["logit_mix"]["endpoint"] if method == "logit_mix" else ""])
        evidence = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "data_kind": result["data_kind"], "dataset": result["dataset"], "split": "validation",
                    "feature_manifest": manifest_path.as_posix(), "freeze_sha256": result["freeze"]["sha256"],
                    "k_values": protocol["k_values"], "seeds": protocol["seeds"],
                    "train_count": len(bundle.train_pool.sample_ids), "validation_count": len(bundle.validation.sample_ids),
                    "class_count": len(bundle.text.class_names), "environment": environment(),
                    "cpu_threads": torch.get_num_threads(), "paired_predictions": True,
                    "test_data_consumed": False}
        (output / "evidence.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
        print(f"Validation summary: {summary_path}")
        print(f"Frozen manifest: {output / 'results' / 'freeze.json'}")
        print(f"Freeze SHA-256: {evidence['freeze_sha256']}")
    except (ConfigurationError, RuntimeError, ValueError, OSError) as exc:
        parser.exit(2, f"fewshot-handoff: {exc}\n")


if __name__ == "__main__":
    main()
