"""R18: frozen few-shot test runs (`clip-eval fewshot`).

Per dataset, hyperparameters are selected ONCE on validation data (R17 `run_validation`, which pools
every declared k and seed) and frozen. Each test cell (dataset, method, k, seed) then refits its heads
on the frozen sample with the frozen settings and scores the official test split once. The CLI filters
(--datasets/--k/--seeds/--methods) restrict test cells only; selection always uses the full protocol.
Nothing is ever selected from test metrics.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np

from ..config import ConfigurationError, load_yaml, repository_root
from ..metrics import classification_metrics
from ..predictions import write_predictions
from .artifacts import environment, validate_frozen
from .contracts import FEATURE_SPACE, FeatureBundle, FeaturePartition, content_hash
from .sampling import sample_k_shot

DEFAULT_CONFIG = "configs/experiments/fewshot.yaml"
CLI_METHODS = ("baseline", "init", "mix")
# CLI method -> result rows ("arms"). `init` runs both arms with the same frozen SGD settings.
ARMS = {"zero_shot": ("zero_shot",), "baseline": ("linear_probe",),
        "init": ("text_init_sgd", "random_init_sgd"), "mix": ("logit_mix",)}
CSV_COLUMNS = ("dataset", "method", "arm", "k", "seed", "top1_accuracy", "mean_per_class_accuracy",
               "macro_f1", "settings", "freeze_sha256", "run_id", "created_at_utc", "data_kind")


@dataclass(frozen=True)
class Cell:
    dataset: str
    method: str          # baseline / init / mix / zero_shot
    k: int
    seed: int | None     # None for the k=0 zero-shot cell

    @property
    def arms(self) -> tuple[str, ...]:
        return ARMS[self.method]

    def label(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "method": self.method, "k": self.k, "seed": self.seed}

    def stem(self, arm: str) -> str:
        return f"{arm}_k{self.k}" if self.seed is None else f"{arm}_k{self.k}_s{self.seed}"


def _hyperparameters(protocol: dict[str, Any]) -> dict[str, Any]:
    return {"linear_probe": {"c_values": protocol["linear_probe"]["c_values"],
                             "tolerance": protocol["linear_probe"]["tolerance"],
                             "max_iterations": protocol["linear_probe"]["max_iterations"]},
            "initialization": {"learning_rates": protocol["sgd"]["learning_rates"],
                               "lambdas": protocol["sgd"]["lambdas"], "steps": protocol["sgd"]["steps"]},
            "logit_mix": {"alpha_values": protocol["mixing"]["alpha_values"],
                          "beta_values": protocol["mixing"]["beta_values"]}}


def _root_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repository_root() / path


def load_experiment(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Parse the experiment YAML and reject any divergence from the frozen protocol."""
    from .selection import load_protocol
    raw = load_yaml(path)
    try:
        protocol_path = raw["protocol"]
        protocol = load_protocol(protocol_path)
        datasets = dict(raw["datasets"])
        k_values, seeds, methods = list(raw["k"]), list(raw["seeds"]), list(raw["methods"])
        hyper = json.loads(json.dumps(raw["hyperparameters"]))
        output_dir = raw.get("output_dir", "outputs/metrics/fewshot")
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid few-shot experiment config {path}: {exc!r}") from exc
    if not datasets or not set(datasets) <= set(protocol["primary_metrics"]):
        raise ConfigurationError("Experiment datasets must be a nonempty subset of the protocol datasets")
    if 0 in k_values and k_values.count(0) != 1:
        raise ConfigurationError("k=0 (zero-shot) may be listed at most once")
    if [k for k in k_values if k != 0] != protocol["k_values"]:
        raise ConfigurationError("Experiment k values differ from the protocol (k=0 plus the frozen k_values)")
    if seeds != protocol["seeds"]:
        raise ConfigurationError("Experiment seeds differ from the protocol")
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(CLI_METHODS):
        raise ConfigurationError(f"Experiment methods must be unique values from {list(CLI_METHODS)}")
    if not isinstance(hyper, dict) or not isinstance(hyper.get("initialization"), dict) \
            or "early_stopping" not in hyper["initialization"] or hyper["initialization"]["early_stopping"] is not None:
        raise ConfigurationError("initialization.early_stopping must be present and null (fixed update budget)")
    hyper["initialization"].pop("early_stopping")
    if hyper != _hyperparameters(protocol):
        raise ConfigurationError("Experiment hyperparameters differ from the protocol grids")
    return {"config_path": raw["_config_path"], "protocol_path": str(protocol_path), "protocol": protocol,
            "protocol_sha256": content_hash(protocol), "datasets": datasets, "k": k_values, "seeds": seeds,
            "methods": methods, "hyperparameters": hyper, "output_dir": output_dir}


def _subset(name: str, requested: Sequence[Any] | None, allowed: Sequence[Any]) -> list[Any]:
    if requested is None:
        return list(allowed)
    values = list(requested)
    if not values or len(set(values)) != len(values):
        raise ConfigurationError(f"--{name} must be a nonempty list without duplicates")
    extra = [value for value in values if value not in allowed]
    if extra:
        raise ConfigurationError(f"--{name} values {extra} are not in the experiment config {list(allowed)}")
    return [value for value in allowed if value in values]


def build_grid(exp: dict[str, Any], datasets: Sequence[str] | None = None, k: Sequence[int] | None = None,
               seeds: Sequence[int] | None = None, methods: Sequence[str] | None = None) -> dict[str, Any]:
    """Effective test cells. k=0 gives one zero-shot cell per dataset, independent of seeds/methods."""
    names = _subset("datasets", datasets, list(exp["datasets"]))
    ks = _subset("k", k, exp["k"])
    seed_list = _subset("seeds", seeds, exp["seeds"])
    method_list = _subset("methods", methods, exp["methods"])
    cells = []
    for name in names:
        if 0 in ks:
            cells.append(Cell(name, "zero_shot", 0, None))
        for shots in (value for value in ks if value != 0):
            for seed in seed_list:
                cells.extend(Cell(name, method, shots, seed) for method in method_list)
    rows = sum(len(cell.arms) for cell in cells)
    return {"datasets": names, "k": ks, "seeds": seed_list, "methods": method_list, "cells": cells,
            "cell_count": len(cells), "row_count": rows}


def cell_files(output_dir: Path, cell: Cell) -> list[tuple[str, Path, Path]]:
    root = output_dir / cell.dataset / "test"
    return [(arm, root / f"{cell.stem(arm)}.json", root / f"{cell.stem(arm)}.predictions.jsonl")
            for arm in cell.arms]


def is_done(output_dir: Path, cell: Cell) -> bool:
    return all(result.is_file() and predictions.is_file() for _, result, predictions in cell_files(output_dir, cell))


def describe_grid(grid: dict[str, Any], output_dir: Path) -> str:
    cells = grid["cells"]
    done = [is_done(output_dir, cell) for cell in cells]
    lines = [f"cells: {grid['cell_count']}   result rows: {grid['row_count']}   "
             f"done: {sum(done)}   pending: {len(done) - sum(done)}",
             "init emits 2 result rows per cell (text_init_sgd, random_init_sgd) with the same frozen SGD settings;",
             "zero_shot (k=0) is one cell per dataset, independent of --seeds/--methods;",
             "selection always uses the full protocol grid on validation data; filters only restrict test cells.",
             f"datasets={grid['datasets']} k={grid['k']} seeds={grid['seeds']} methods={grid['methods']}"]
    groups: dict[tuple[str, str], list[tuple[Cell, bool]]] = {}
    for cell, flag in zip(cells, done):
        groups.setdefault((cell.dataset, cell.method), []).append((cell, flag))
    for (dataset, method), items in groups.items():
        ks = sorted({cell.k for cell, _ in items})
        sd = sorted({cell.seed for cell, _ in items if cell.seed is not None})
        rows = sum(len(cell.arms) for cell, _ in items)
        lines.append(f"  {dataset:16s} {method:10s} k={ks} seeds={sd} cells={len(items)} rows={rows} "
                     f"done={sum(flag for _, flag in items)}")
    if len(cells) <= 30:
        lines.append("cell table (dataset method k seed rows status):")
        for cell, flag in zip(cells, done):
            lines.append(f"  {cell.dataset} {cell.method} k={cell.k} seed={cell.seed} rows={len(cell.arms)} "
                         f"{'done' if flag else 'pending'}")
    return "\n".join(lines)


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=repository_root(), capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _default_hooks() -> SimpleNamespace:
    from ..features import get_features
    from ..model import ClipModel
    from .cache import prepare_feature_bundle
    from .selection import run_validation
    return SimpleNamespace(
        model=lambda config: ClipModel(config["model"]["id"], revision=config["model"]["revision"]),
        prepare=prepare_feature_bundle, features=get_features,
        select=lambda bundle, protocol, directory: run_validation(bundle, protocol, directory)["freeze"])


def check_test_partition(test: Any, bundle: FeatureBundle) -> FeaturePartition:
    """Independent test provenance check against the validated selection bundle."""
    metadata = test.metadata
    context = metadata.get("context", {})
    expected = {"dataset": bundle.metadata["dataset"], "version": bundle.metadata["version"],
                "class_names": list(bundle.text.class_names), "model": bundle.metadata["model"],
                "feature_space": FEATURE_SPACE, "split": "test", "source_split": "test"}
    mismatched = [key for key, value in expected.items() if context.get(key) != value]
    if metadata.get("preprocessing_sha256") != bundle.metadata["preprocessing_sha256"]:
        mismatched.append("preprocessing_sha256")
    if mismatched:
        raise ConfigurationError(f"Test features differ from the frozen bundle in: {mismatched}")
    partition = FeaturePartition(test.features, test.targets, tuple(test.item_ids), "test")
    partition.validate(len(bundle.text.class_names), "test")
    overlap = set(partition.sample_ids) & (set(bundle.train_pool.sample_ids) | set(bundle.validation.sample_ids))
    if overlap:
        raise ConfigurationError("Test sample IDs overlap the training pool or validation partition")
    return partition


def _existing_results(output_dir: Path, dataset: str) -> list[Path]:
    root = output_dir / dataset / "test"
    return sorted(path for path in root.glob("*.json")) if root.is_dir() else []


def _check_freeze_consistency(output_dir: Path, dataset: str, freeze_sha: str | None, skip: Iterable[Path] = ()) -> None:
    ignored = set(skip)
    for path in _existing_results(output_dir, dataset):
        if path in ignored:
            continue
        recorded = json.loads(path.read_text(encoding="utf-8")).get("freeze_sha256")
        if freeze_sha is None or recorded != freeze_sha:
            raise ConfigurationError(
                f"{path} was produced under a different (or missing) selection freeze than the current one. "
                "Use --force to recompute those cells or remove the dataset output folder.")


def _freeze_on_disk(output_dir: Path, dataset: str, protocol_sha256: str | None = None) -> dict[str, Any] | None:
    """Stored freeze, checked against its own digest and (if given) the current protocol. Needs no data."""
    path = output_dir / dataset / "selection" / "freeze.json"
    if not path.is_file():
        return None
    freeze = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(freeze, dict) or "sha256" not in freeze:
        raise ConfigurationError(f"{path} is not a freeze manifest")
    if freeze["sha256"] != content_hash({key: value for key, value in freeze.items() if key != "sha256"}):
        raise ConfigurationError(f"{path} digest mismatch (edited or corrupted); delete the selection folder")
    if protocol_sha256 is not None and freeze.get("protocol_sha256") != protocol_sha256:
        raise ConfigurationError(f"{path} was selected under a different protocol; delete the selection folder")
    return freeze


def _load_or_select(output_dir: Path, dataset: str, bundle: FeatureBundle, protocol: dict[str, Any], hooks: Any) -> dict:
    selection_dir = output_dir / dataset / "selection"
    freeze = _freeze_on_disk(output_dir, dataset)
    if freeze is not None:
        return freeze
    if selection_dir.exists() and any(selection_dir.iterdir()):
        raise ConfigurationError(f"{selection_dir} has no freeze.json (interrupted selection); delete that folder")
    return hooks.select(bundle, protocol, selection_dir)


def _fit_and_score(cell: Cell, bundle: FeatureBundle, freeze: dict[str, Any], test: FeaturePartition,
                   probes: dict[tuple[int, int], Any]) -> list[dict[str, Any]]:
    from .classifiers import fit_linear_probe, fit_sgd, mix_logits
    protocol = freeze["protocol"]
    classes = bundle.text.class_names
    cosines = test.features.astype(np.float64) @ bundle.text.weights.astype(np.float64).T
    if cell.method == "zero_shot":
        return [{"arm": "zero_shot", "scores": cosines, "settings": {}, "sample": None, "classifier": None,
                 "extra": {"text_identity": bundle.text.identity}}]
    sample = sample_k_shot(bundle.train_pool, classes, cell.k, cell.seed)
    if sample.as_dict() not in freeze["samples"]:
        raise ConfigurationError(f"Recreated sample for k={cell.k}, seed={cell.seed} is not in the freeze")
    frozen = freeze["selected"][str(cell.k)]

    def probe():
        key = (cell.k, cell.seed)
        if key not in probes:
            probes[key] = fit_linear_probe(bundle.train_pool, sample, classes, c=frozen["linear_probe"]["C"],
                                           tolerance=protocol["linear_probe"]["tolerance"],
                                           max_iterations=protocol["linear_probe"]["max_iterations"])
        return probes[key]

    base = {"sample": sample.as_dict()}
    if cell.method == "baseline":
        head = probe()
        return [{**base, "arm": "linear_probe", "scores": head.scores(test.features),
                 "settings": frozen["linear_probe"], "classifier": head.record(), "extra": {}}]
    if cell.method == "init":
        init = frozen["initialization"]
        results = []
        for arm, initialization in (("text_init_sgd", "text"), ("random_init_sgd", "random")):
            head = fit_sgd(bundle.train_pool, sample, bundle.text, initialization=initialization,
                           learning_rate=init["learning_rate"], regularization=init["lambda"], steps=init["steps"])
            results.append({**base, "arm": arm, "scores": head.scores(test.features), "settings": init,
                            "classifier": head.record(), "extra": {}})
        return results
    if cell.method == "mix":
        head = probe()
        mixture = frozen["logit_mix"]
        scores = mix_logits(cosines, head.scores(test.features), alpha=mixture["alpha"], beta=mixture["beta"])
        return [{**base, "arm": "logit_mix", "scores": scores, "settings": mixture, "classifier": None,
                 "extra": {"endpoint": mixture["endpoint"], "text_identity": bundle.text.identity,
                           "linear_probe_identity": head.identity}}]
    raise ConfigurationError(f"Unknown method {cell.method}")


def _write_cell(output_dir: Path, cell: Cell, bundle: FeatureBundle, freeze: dict[str, Any], test: FeaturePartition,
                run_id: str, git: dict[str, Any], probes: dict) -> None:
    classes = list(bundle.text.class_names)
    files = {arm: (result, predictions) for arm, result, predictions in cell_files(output_dir, cell)}
    for item in _fit_and_score(cell, bundle, freeze, test, probes):
        values = np.asarray(item["scores"])
        if values.shape != (len(test.sample_ids), len(classes)) or not np.isfinite(values).all():
            raise ConfigurationError("Test scores must be finite and aligned with test examples/classes")
        metrics = classification_metrics(test.targets, values, classes)
        predictions = metrics.pop("predictions")
        result_path, prediction_path = files[item["arm"]]
        artifact = write_predictions(prediction_path, test.sample_ids, test.targets, predictions, classes,
                                     expected_metrics=metrics)
        record = {"schema_version": 1, "run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "dataset": bundle.metadata["dataset"], "data_kind": bundle.metadata["data_kind"],
                  "split": "test", "method": cell.method, "arm": item["arm"],
                  "k": cell.k, "seed": cell.seed, "settings": item["settings"],
                  "freeze_sha256": freeze["sha256"], "protocol_sha256": freeze["protocol_sha256"],
                  "input_identities": {**bundle.identities(), "test": test.identity},
                  "sample": item["sample"], "classifier": item["classifier"], **item["extra"],
                  "metrics": metrics, "prediction_artifact": artifact, "environment": environment(), "git": git,
                  "warning": "Official TEST-split result from frozen validation-selected settings; never used "
                             "for selection. Synthetic inputs are not benchmark measurements."}
        _write_json(result_path, record)


def rebuild_csv(output_dir: Path, datasets: Iterable[str], protocol_sha256: str | None = None) -> Path | None:
    try:
        return _rebuild_csv(output_dir, list(datasets), protocol_sha256)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ConfigurationError(f"Malformed few-shot result file under {output_dir}: {exc!r}") from exc


def _rebuild_csv(output_dir: Path, datasets: list[str], protocol_sha256: str | None) -> Path | None:
    order = {name: index for index, name in enumerate(("zero_shot", *CLI_METHODS))}
    arm_order = {arm: index for index, arm in enumerate(
        arm for method in ("zero_shot", *CLI_METHODS) for arm in ARMS[method])}
    rows = []
    for dataset in datasets:
        freeze = _freeze_on_disk(output_dir, dataset, protocol_sha256)
        _check_freeze_consistency(output_dir, dataset, freeze["sha256"] if freeze else None)
        for path in _existing_results(output_dir, dataset):
            record = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"dataset": dataset, "method": record["method"], "arm": record["arm"],
                         "k": record["k"], "seed": "" if record["seed"] is None else record["seed"],
                         **{key: record["metrics"][key] for key in
                            ("top1_accuracy", "mean_per_class_accuracy", "macro_f1")},
                         "settings": json.dumps(record["settings"], sort_keys=True),
                         "freeze_sha256": record["freeze_sha256"], "run_id": record["run_id"],
                         "created_at_utc": record["created_at_utc"], "data_kind": record["data_kind"]})
    if not rows:
        return None
    names = list(datasets)
    rows.sort(key=lambda r: (names.index(r["dataset"]), r["k"], -1 if r["seed"] == "" else r["seed"],
                             order[r["method"]], arm_order[r["arm"]]))
    path = output_dir / "fewshot-test.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_fewshot(config_path: str | Path = DEFAULT_CONFIG, *, datasets: Sequence[str] | None = None,
                k: Sequence[int] | None = None, seeds: Sequence[int] | None = None,
                methods: Sequence[str] | None = None, dry_run: bool = False, force: bool = False,
                cache_root: str | Path | None = None, output_dir: str | Path | None = None,
                batch_size: int = 64, argv: Sequence[str] | None = None, experiment: dict[str, Any] | None = None,
                hooks: Any = None) -> Path | None:
    """Run (or preview) the frozen test grid. Returns the run-info path, or None for a dry run."""
    exp = experiment if experiment is not None else load_experiment(config_path)
    grid = build_grid(exp, datasets, k, seeds, methods)
    out = Path(output_dir) if output_dir is not None else _root_path(exp["output_dir"])
    if dry_run:
        print(describe_grid(grid, out))
        return None
    if batch_size < 1:
        raise ConfigurationError("--batch-size must be positive")
    hooks = hooks or _default_hooks()
    protocol = exp["protocol"]
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    run_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    git = _git_state()
    ran: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    freezes: dict[str, str] = {}
    for dataset in grid["datasets"]:
        cells = [cell for cell in grid["cells"] if cell.dataset == dataset]
        pending = [cell for cell in cells if force or not is_done(out, cell)]
        skipped.extend(cell.label() for cell in cells if cell not in pending)
        if not pending:
            disk = _freeze_on_disk(out, dataset, exp["protocol_sha256"])
            _check_freeze_consistency(out, dataset, disk["sha256"] if disk else None)
            if disk:
                freezes[dataset] = disk["sha256"]
            continue
        config = load_yaml(exp["datasets"][dataset])
        if config.get("dataset") != dataset:
            raise ConfigurationError(f"{exp['datasets'][dataset]} declares dataset {config.get('dataset')!r}, "
                                     f"not {dataset!r}")
        if not protocol["starting_prompts"].get(dataset, {}).get("strategy_id"):   # fail before loading CLIP
            raise ConfigurationError(f"{dataset} requires a versioned starting prompt from R12 in the protocol")
        _freeze_on_disk(out, dataset, exp["protocol_sha256"])
        model = hooks.model(config)
        bundle = hooks.prepare(config, protocol, cache_root=cache_root, model=model, batch_size=batch_size)
        freeze = _load_or_select(out, dataset, bundle, protocol, hooks)
        validate_frozen(freeze, bundle, protocol)          # test features are only opened after this passes
        rewritten = [path for cell in pending for _, path, _ in cell_files(out, cell)]
        _check_freeze_consistency(out, dataset, freeze["sha256"], skip=rewritten)
        test = check_test_partition(hooks.features(config, "test", model=model, batch_size=batch_size,
                                                   cache_root=cache_root), bundle)
        freezes[dataset] = freeze["sha256"]
        probes: dict = {}
        for cell in pending:
            _write_cell(out, cell, bundle, freeze, test, run_id, git, probes)
            ran.append(cell.label())
    csv_path = rebuild_csv(out, exp["datasets"], exp["protocol_sha256"])
    finished = datetime.now(timezone.utc)
    info = {"schema_version": 1, "run_id": run_id, "argv": list(sys.argv[1:] if argv is None else argv),
            "config": exp["config_path"], "git": git, "model": protocol["model"],
            "protocol_path": exp["protocol_path"], "protocol_sha256": exp["protocol_sha256"],
            "freeze_sha256": freezes, "force": force, "split": "test",
            "effective_grid": {key: grid[key] for key in ("datasets", "k", "seeds", "methods")}
                              | {"cell_count": grid["cell_count"], "row_count": grid["row_count"],
                                 "cells": [cell.label() for cell in grid["cells"]]},
            "ran_cells": ran, "skipped_cells": skipped, "results_csv": None if csv_path is None else str(csv_path),
            "environment": environment(), "started_at_utc": started.isoformat(),
            "finished_at_utc": finished.isoformat(), "runtime_seconds": round(time.monotonic() - clock, 3)}
    path = out / "runs" / f"run_{run_id}.json"
    _write_json(path, info)
    return path
