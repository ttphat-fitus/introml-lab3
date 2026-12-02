"""Create report-ready tables and figures from frozen test comparison JSONs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .config import ConfigurationError, repository_root
from .predictions import paired_data_status


def _read_final_result(path: str | Path) -> dict[str, Any]:  # ĐỌC FILE VÀ TỪ CHỐI NẾU NÓ KHÔNG LÀ KẾT QUẢ TRÊN TEST
    result_path = Path(path)
    if not result_path.is_absolute():
        result_path = repository_root() / result_path
    if not result_path.is_file():
        raise ConfigurationError(f"Final comparison result not found: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("split") != "test" or not {"baseline", "selected"} <= result.keys():
        raise ConfigurationError(f"Expected a frozen final test comparison result: {result_path}")
    result["_path"] = str(result_path)
    return result


def _mpca(run: dict[str, Any]) -> float:
    metrics = run["metrics"]
    if "mean_per_class_accuracy" in metrics:
        return float(metrics["mean_per_class_accuracy"])
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    support = matrix.sum(axis=1)
    return float(np.mean(np.diag(matrix)[support > 0] / support[support > 0]))


def create_report_artifacts(result_paths: list[str | Path], output_dir: str | Path | None = None) -> tuple[Path, Path]: # GÔM KẾT QUẢ THÀNH BẢNG VÀ BIỂU ĐÒ CỘT
    results = [_read_final_result(path) for path in result_paths]
    if not results:
        raise ConfigurationError("Pass at least one final test result JSON")
    dataset_names = [str(result["dataset"]) for result in results]
    display_names = {
        "cifar10": "CIFAR-10",
        "oxford_iiit_pet": "Oxford-IIIT Pet",
    }
    if len(set(dataset_names)) != len(dataset_names):
        raise ConfigurationError("Pass at most one final comparison result per dataset")

    root = repository_root()
    output_root = Path(output_dir) if output_dir else root / "outputs"
    if not output_root.is_absolute():
        output_root = root / output_root
    metric_dir = output_root / "metrics"
    figure_dir = output_root / "figures"
    metric_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    summary_path = metric_dir / "prompt-comparison.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "strategy", "top1_accuracy", "mean_per_class_accuracy", "macro_f1", "delta_top1_vs_baseline", "delta_mpca_vs_baseline", "delta_macro_f1_vs_baseline", "source_result", "paired_data_status"])
        for result in results:
            baseline = result["baseline"]
            selected = result["selected"]
            dataset = result["dataset"]
            writer.writerow(
                [
                    dataset,
                    baseline["prompt"]["id"],
                    baseline["metrics"]["top1_accuracy"],
                    _mpca(baseline),
                    baseline["metrics"]["macro_f1"],
                    0.0,
                    0.0,
                    0.0,
                    Path(result["_path"]).name,
                    paired_data_status(baseline),
                ]
            )
            writer.writerow(
                [
                    dataset,
                    selected["prompt"]["id"],
                    selected["metrics"]["top1_accuracy"],
                    _mpca(selected),
                    selected["metrics"]["macro_f1"],
                    result["delta_selected_minus_baseline"]["top1_accuracy"],
                    _mpca(selected) - _mpca(baseline),
                    result["delta_selected_minus_baseline"]["macro_f1"],
                    Path(result["_path"]).name,
                    paired_data_status(selected),
                ]
            )

    class_path = metric_dir / "per-class-comparison.csv"
    with class_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "strategy", "class", "precision", "recall", "f1", "support"])
        for result in results:
            for run_key in ("baseline", "selected"):
                run = result[run_key]
                for class_name, values in run["metrics"]["per_class"].items():
                    writer.writerow(
                        [
                            result["dataset"],
                            run["prompt"]["id"],
                            class_name,
                            values["precision"],
                            values["recall"],
                            values["f1"],
                            values["support"],
                        ]
                    )

    metrics = [("Top-1 accuracy", "top1_accuracy"), ("Macro-F1", "macro_f1")]
    figure, axes = plt.subplots(1, len(metrics), figsize=(12, 5), constrained_layout=True)
    x = np.arange(len(results), dtype=np.float32)
    width = 0.34
    for axis, (title, metric_key) in zip(axes, metrics):
        baseline_values = [result["baseline"]["metrics"][metric_key] for result in results]
        selected_values = [result["selected"]["metrics"][metric_key] for result in results]
        axis.bar(x - width / 2, baseline_values, width, label="Paper-release prompt baseline", color="#465c76")
        axis.bar(x + width / 2, selected_values, width, label="Validation-selected prompt", color="#46a08f")
        axis.set_title(title)
        axis.set_xticks(x, [display_names.get(name, name) for name in dataset_names], rotation=12, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("Score")
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, frameon=False)
    figure.suptitle("CLIP prompt comparison on official test splits")
    figure_path = figure_dir / "prompt-comparison.png"
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return summary_path, figure_path

from .fewshot_reporting import generate_r22_artifacts as generate_r22_artifacts

