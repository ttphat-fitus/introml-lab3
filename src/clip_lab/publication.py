"""Read-only contracts and diagnostics for frozen research publication inputs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

METHOD_ARMS = {"zero_shot": "zero_shot", "linear_probe": "baseline",
               "text_init_sgd": "init", "random_init_sgd": "init", "logit_mix": "mix"}


def validate_population(rows, protocols):
    seen = set()
    for row in rows:
        dataset, arm = row["dataset"], row["arm"]
        if dataset not in protocols or arm not in METHOD_ARMS or row["method"] != METHOD_ARMS[arm]:
            raise ValueError("Unknown dataset or incompatible method/arm")
        key = (dataset, arm, str(row["k"]), str(row["seed"]))
        if key in seen:
            raise ValueError(f"Duplicate publication row: {key}")
        seen.add(key)
        metric = protocols[dataset]["primary_metrics"][dataset]
        for name in {metric, "top1_accuracy", "macro_f1"}:
            value = float(row[name])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid fraction metric {name} in {key}")
    expected = set()
    for dataset, protocol in protocols.items():
        expected.add((dataset, "zero_shot", "0", ""))
        expected.update((dataset, arm, str(k), str(seed))
                        for arm in METHOD_ARMS if arm != "zero_shot"
                        for k in protocol["k_values"] for seed in protocol["seeds"])
    if seen != expected:
        raise ValueError(f"Incomplete publication population: missing={sorted(expected-seen)[:5]}, extra={sorted(seen-expected)[:5]}")


def checked_inputs(root):
    from .fewshot.contracts import content_hash
    root = Path(root)
    base = root / "outputs/metrics/fewshot"
    freezes = {p.parent.parent.name: json.loads(p.read_text())
               for p in sorted(base.glob("*/selection/freeze.json"))}
    if set(freezes) != {"cifar10", "oxford_iiit_pet", "cub200"}:
        raise ValueError("Expected all three frozen datasets")
    for freeze in freezes.values():
        if (freeze["sha256"] != content_hash({k: v for k, v in freeze.items() if k != "sha256"})
                or freeze["protocol_sha256"] != content_hash(freeze["protocol"])):
            raise ValueError("Corrupt frozen identity")
    with (base / "fewshot-test.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    validate_population(rows, {d: f["protocol"] for d, f in freezes.items()})
    records = {}
    for dataset in freezes:
        for path in sorted((base / dataset / "test").glob("*.json")):
            run = json.loads(path.read_text())
            key = (dataset, run["arm"], str(run["k"]), "" if run["seed"] is None else str(run["seed"]))
            if key in records:
                raise ValueError(f"Duplicate run JSON: {key}")
            records[key] = (path, run)
    if set(records) != {(r["dataset"], r["arm"], r["k"], r["seed"]) for r in rows}:
        raise ValueError("Run JSON population differs from CSV")
    test_identities = {}
    for row in rows:
        dataset = row["dataset"]
        key = (dataset, row["arm"], row["k"], row["seed"])
        test_identity = records[key][1]["input_identities"].get("test")
        if not test_identity or (dataset in test_identities and test_identities[dataset] != test_identity):
            raise ValueError("Incompatible test feature identities")
        test_identities[dataset] = test_identity
        path, run = records[dataset, row["arm"], row["k"], row["seed"]]
        freeze = freezes[dataset]
        if (row["freeze_sha256"] != freeze["sha256"] or run["freeze_sha256"] != freeze["sha256"]
                or run["protocol_sha256"] != freeze["protocol_sha256"]
                or any(run["input_identities"].get(key) != value for key, value in freeze["input_identities"].items())
                or run["dataset"] != dataset or run["method"] != row["method"]
                or run["split"] != "test" or run["data_kind"] != "benchmark"):
            raise ValueError(f"Incompatible frozen identity: {path}")
        if json.loads(row["settings"]) != run["settings"]:
            raise ValueError(f"CSV/JSON settings mismatch: {path}")
        if run["arm"] != "zero_shot":
            kind = "initialization" if run["method"] == "init" else "linear_probe" if run["method"] == "baseline" else "logit_mix"
            expected_settings = freeze["selected"][str(run["k"])][kind]
            expected_sample = next(item for item in freeze["samples"] if item["k"] == run["k"] and item["seed"] == run["seed"])
            if run["settings"] != expected_settings or run["sample"] != expected_sample:
                raise ValueError(f"Run differs from frozen settings/sample: {path}")
        for metric in ("top1_accuracy", "mean_per_class_accuracy", "macro_f1"):
            if not math.isclose(float(row[metric]), run["metrics"][metric], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"CSV/JSON metric mismatch: {path}/{metric}")
    return rows, freezes, records


def pet_diagnostic(root):
    base = Path(root) / "outputs/metrics/fewshot/oxford_iiit_pet/selection"
    selection = json.loads((base / "selection.json").read_text())
    freeze = json.loads((base / "freeze.json").read_text())
    result = []
    for k in ("1", "2"):
        settings = freeze["selected"][k]["initialization"]
        for candidate in selection["by_k"][k]["candidates"]["initialization"]:
            if candidate["settings"] != settings:
                continue
            rows = candidate["rows"]
            expected = {(seed, arm) for seed in freeze["protocol"]["seeds"]
                        for arm in ("text_init_sgd", "random_init_sgd")}
            if len(rows) != len(expected) or {(r["seed"], r["method"]) for r in rows} != expected:
                raise ValueError("Incomplete Pet candidate")
            means = {arm: sum(r["metrics"]["mean_per_class_accuracy"] for r in rows if r["method"] == arm)
                     / len(freeze["protocol"]["seeds"]) for arm in ("text_init_sgd", "random_init_sgd")}
            result.append({"k": int(k), **settings, **means,
                           "pooled_validation_mpca": sum(means.values()) / 2,
                           "freeze_sha256": freeze["sha256"]})
    if len(result) != 2:
        raise ValueError("Selected Pet settings not found")
    return result


def example_index(root, records):
    from .predictions import pair_predictions
    base_path, base = records["cub200", "linear_probe", "16", "0"]
    mix_path, mix = records["cub200", "logit_mix", "16", "0"]
    paired = pair_predictions(base, mix, base_path.parent, mix_path.parent)
    classes = paired["class_names"]
    pools = {"recovered": [], "regressed": [], "both_wrong": []}
    for i, (truth, left, right) in enumerate(zip(paired["y_true"], paired["left_predictions"], paired["right_predictions"])):
        category = "recovered" if left != truth and right == truth else "regressed" if left == truth and right != truth else "both_wrong" if left != truth and right != truth else None
        if category:
            pools[category].append(i)
    result = []
    for category, count in (("recovered", 6), ("regressed", 5), ("both_wrong", 5)):
        for i in sorted(pools[category], key=lambda i: paired["sample_ids"][i])[:count]:
            result.append({"category": category, "sample_id": paired["sample_ids"][i],
                           "truth": classes[int(paired["y_true"][i])],
                           "linear_probe": classes[int(paired["left_predictions"][i])],
                           "logit_mix": classes[int(paired["right_predictions"][i])],
                           "dataset": "cub200", "k": 16, "seed": 0,
                           "freeze_sha256": base["freeze_sha256"],
                           "sources": [p.relative_to(root).as_posix() for p in (base_path, mix_path)],
                           "prediction_artifacts": [r["prediction_artifact"] for r in (base, mix)],
                           "settings": {"linear_probe": base["settings"], "logit_mix": mix["settings"]}})
    if len(result) != 16:
        raise ValueError("Insufficient qualitative examples")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write diagnostics and example index, without fitting models")
    args = parser.parse_args()
    root = Path.cwd()
    rows, freezes, records = checked_inputs(root)
    diagnostic = pet_diagnostic(root)
    examples = example_index(root, records)
    directory = root / "outputs/metrics/publication"
    for name, data in (("pet-selection-diagnostic.json", diagnostic), ("cub200-examples.json", examples)):
        path = directory / name
        if args.write:
            directory.mkdir(exist_ok=True)
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        elif not path.is_file() or json.loads(path.read_text()) != data:
            raise ValueError(f"Stale publication derivative: {path}; regenerate with --write")
    print(f"Validated {len(rows)} frozen rows; {len(examples)} paired CUB examples; Pet selection diagnostic checked.")


if __name__ == "__main__":
    main()
