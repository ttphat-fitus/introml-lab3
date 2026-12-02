"""Generate R22 few-shot accuracy curves, summary tables, and CUB-200 confusion matrices."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import repository_root

DATASET_DISPLAY = {
    "cifar10": "CIFAR-10 (10 classes)",
    "oxford_iiit_pet": "Oxford-IIIT Pet (37 classes)",
    "cub200": "CUB-200-2011 (200 classes)",
}
DATASET_ORDER = ["cifar10", "oxford_iiit_pet", "cub200"]

METHOD_DISPLAY = {
    "zero_shot": "Zero-Shot",
    "baseline": "Baseline (Linear Probe)",
    "init": "Text-Init Linear Probe",
    "mix": "Text-Init + Logit Mix (Ours)",
}
METHOD_STYLE = {
    "zero_shot": {"color": "#2ca02c", "marker": "D", "linestyle": ":"},
    "baseline": {"color": "#6c757d", "marker": "o", "linestyle": "--"},
    "init": {"color": "#1f77b4", "marker": "s", "linestyle": "-."},
    "mix": {"color": "#d62728", "marker": "^", "linestyle": "-"},
}
PREFERRED_METHOD_ORDER = ["baseline", "init", "mix", "zero_shot"]
SHOT_ORDER = [0, 1, 2, 4, 8, 16]

COL_ALIASES = {
    "dataset_name": "dataset",
    "benchmark": "dataset",
    "strategy": "method",
    "variant": "method",
    "mode": "method",
    "approach": "method",
    "shots": "k",
    "shot": "k",
    "num_shots": "k",
    "k_shot": "k",
    "accuracy": "top1_accuracy",
    "top1": "top1_accuracy",
    "test_top1_accuracy": "top1_accuracy",
    "test_top1": "top1_accuracy",
    "mpca": "mean_per_class_accuracy",
    "test_mpca": "mean_per_class_accuracy",
    "test_mean_per_class_accuracy": "mean_per_class_accuracy",
    "f1": "macro_f1",
    "test_macro_f1": "macro_f1",
}


def load_fewshot_records(fewshot_dir: Path) -> list[dict]:
    primary_csv = fewshot_dir / "fewshot-test.csv"
    if primary_csv.is_file():
        csv_files = [primary_csv]
    else:
        csv_files = [p for p in sorted(fewshot_dir.glob("*.csv")) if not p.name.startswith("fewshot-stats-")]

    if not csv_files:
        raise FileNotFoundError(f"No per-run few-shot CSV found in {fewshot_dir}.")

    dedup: dict[tuple[str, str, int, str], dict] = {}
    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                continue
            col_map = {raw: COL_ALIASES.get(raw.strip(), raw.strip()) for raw in reader.fieldnames}
            for raw_row in reader:
                row = {col_map[k]: (v.strip() if v is not None else "") for k, v in raw_row.items()}
                required = {"dataset", "method", "k", "seed", "top1_accuracy"}
                if not required.issubset(row.keys()):
                    raise ValueError(
                        f"Missing columns {required - set(row.keys())} in {csv_path.name}. "
                        f"Detected columns: {list(row.keys())}"
                    )

                ds = row["dataset"].lower()
                method = row["method"].lower()
                k = int(float(row["k"]))
                seed = row["seed"]

                parsed = {
                    "dataset": ds,
                    "method": method,
                    "k": k,
                    "seed": seed,
                    "top1_accuracy": float(row["top1_accuracy"]),
                }
                for opt_metric in ("mean_per_class_accuracy", "macro_f1"):
                    if opt_metric in row and row[opt_metric] != "":
                        parsed[opt_metric] = float(row[opt_metric])

                dedup[(ds, method, k, seed)] = parsed

    records = list(dedup.values())
    if not records:
        raise ValueError(f"Loaded 0 records from {[p.name for p in csv_files]}.")

    for metric_name in ("top1_accuracy", "mean_per_class_accuracy", "macro_f1"):
        vals = [r[metric_name] for r in records if metric_name in r]
        if vals and max(vals) <= 1.0001:
            for r in records:
                if metric_name in r:
                    r[metric_name] *= 100.0
    return records


def _ordered_methods(records: list[dict]) -> list[str]:
    present = {r["method"] for r in records}
    ordered = [m for m in PREFERRED_METHOD_ORDER if m in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def plot_metric_curves(records: list[dict], metric_key: str, ylabel: str, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
    methods = _ordered_methods(records)

    for ax, ds_key in zip(axes, DATASET_ORDER):
        ds_rows = [r for r in records if r["dataset"] == ds_key and metric_key in r]
        if not ds_rows:
            ax.set_title(f"{DATASET_DISPLAY.get(ds_key, ds_key)} (No data)")
            continue

        present_shots = [s for s in SHOT_ORDER if any(r["k"] == s for r in ds_rows)]
        x_pos = np.arange(len(present_shots))

        for method_key in methods:
            m_rows = [r for r in ds_rows if r["method"] == method_key]
            if not m_rows:
                continue

            means, stds, valid_x = [], [], []
            for idx, s in enumerate(present_shots):
                vals = [r[metric_key] for r in m_rows if r["k"] == s]
                if vals:
                    valid_x.append(idx)
                    means.append(float(np.mean(vals)))
                    stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

            style = METHOD_STYLE.get(method_key, {"color": None, "marker": "o", "linestyle": "-"})
            ax.errorbar(
                valid_x,
                means,
                yerr=stds,
                label=METHOD_DISPLAY.get(method_key, method_key),
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.8,
                markersize=5.5,
                capsize=3.5,
                elinewidth=1.2,
            )

        ax.set_title(DATASET_DISPLAY.get(ds_key, ds_key), fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in present_shots])
        ax.set_xlabel("Training Shots per Class (k)")
        ax.grid(True, linestyle=":", alpha=0.55)

    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=len(handles), frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def export_summary_tables(records: list[dict], fewshot_dir: Path) -> None:
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for r in records:
        grouped[(r["dataset"], r["method"], r["k"])].append(r["top1_accuracy"])

    present_shots = [s for s in SHOT_ORDER if any(r["k"] == s for r in records)]
    methods = _ordered_methods(records)

    md_lines = [
        "# Few-Shot Top-1 Accuracy Summary (% Mean ± SD across 5 Seeds)",
        "",
        "| Dataset | Method | " + " | ".join(f"k={s}" for s in present_shots) + " |",
        "| :--- | :--- | " + " | ".join(":---:" for _ in present_shots) + " |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Few-shot Top-1 classification accuracy (\% $\text{mean} \pm \text{SD}$ over 5 seeds) across shot counts $k$ using frozen \texttt{clip-ViT-B-32}.}",
        r"\label{tab:fewshot_summary}",
        r"\begin{tabular}{ll" + "c" * len(present_shots) + "}",
        r"\toprule",
        r"Dataset & Method & " + " & ".join(f"$k={s}$" for s in present_shots) + r" \\",
        r"\midrule",
    ]

    for ds_idx, ds_key in enumerate(DATASET_ORDER):
        ds_label = DATASET_DISPLAY.get(ds_key, ds_key)
        for method_key in methods:
            row_cells = []
            for s in present_shots:
                vals = grouped.get((ds_key, method_key, s), [])
                if vals:
                    mean_v = float(np.mean(vals))
                    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    row_cells.append(f"{mean_v:.2f} ± {std_v:.2f}")
                else:
                    row_cells.append("—")
            m_label = METHOD_DISPLAY.get(method_key, method_key)
            md_lines.append(f"| {ds_label} | {m_label} | " + " | ".join(row_cells) + " |")
            tex_cells = [c.replace("±", r"$\pm$") for c in row_cells]
            tex_lines.append(f"{ds_label} & {m_label} & " + " & ".join(tex_cells) + r" \\")
        if ds_idx < len(DATASET_ORDER) - 1:
            tex_lines.append(r"\midrule")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    md_path = fewshot_dir / "summary_table.md"
    tex_path = fewshot_dir / "summary_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Saved Markdown summary table: {md_path}")
    print(f"Saved LaTeX summary table:    {tex_path}")


def _extract_cm_from_json(json_path: Path) -> tuple[np.ndarray | None, list[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    containers = [
        data.get("metrics", {}),
        data.get("selected_strategy", {}).get("metrics", {}),
        data.get("baseline", {}).get("metrics", {}),
        data,
    ]
    for box in containers:
        if isinstance(box, dict) and "confusion_matrix" in box:
            cm = np.asarray(box["confusion_matrix"], dtype=np.float64)
            per_class = box.get("per_class", {})
            if isinstance(per_class, dict) and len(per_class) == cm.shape[0]:
                names = list(per_class.keys())
            elif isinstance(data.get("class_names"), list) and len(data["class_names"]) == cm.shape[0]:
                names = [str(c) for c in data["class_names"]]
            else:
                names = [f"Class {i+1}" for i in range(cm.shape[0])]
            return cm, names
    return None, []


def plot_cub200_confusion_matrices(fewshot_dir: Path, cub_metrics_dir: Path, figures_dir: Path) -> None:
    cm: np.ndarray | None = None
    class_names: list[str] = []
    subtitle = ""

    # 1. Prefer R20 few-shot test JSONs under outputs/metrics/fewshot/cub200/test/
    fewshot_cub_test_dir = fewshot_dir / "cub200" / "test"
    if fewshot_cub_test_dir.is_dir():
        test_jsons = sorted(fewshot_cub_test_dir.glob("*.json"))
        # Prefer mix k=16 if present
        preferred = [p for p in test_jsons if "mix" in p.name.lower() and "16" in p.name]
        for candidate in (preferred + test_jsons):
            cm, class_names = _extract_cm_from_json(candidate)
            if cm is not None:
                subtitle = f"Few-Shot ({candidate.stem})"
                break

    # 2. Fall back to R12 final zero-shot test JSON under outputs/metrics/cub200/
    if cm is None:
        json_candidates = sorted(cub_metrics_dir.glob("*final*.json"), key=lambda p: p.stat().st_mtime)
        for candidate in reversed(json_candidates):
            cm, class_names = _extract_cm_from_json(candidate)
            if cm is not None:
                subtitle = "Zero-Shot (field_guide, n=5,794)"
                break

    if cm is None:
        print("Warning: No CUB-200 confusion matrix found. Skipping confusion matrix plots.")
        return

    cm_norm = np.divide(cm, np.maximum(cm.sum(axis=1, keepdims=True), 1.0)) * 100.0

    # Full 200x200 taxonomic-order matrix
    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)")
    ticks = [0, 49, 99, 149, 199]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t + 1) for t in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t + 1) for t in ticks])
    ax.set_xlabel("Predicted Species Index (1–200, Taxonomic Order)")
    ax.set_ylabel("True Species Index (1–200, Taxonomic Order)")
    ax.set_title(f"CUB-200-2011 Full Confusion Matrix — {subtitle}", fontweight="bold")
    fig.tight_layout()
    full_path = figures_dir / "cub200_confusion_matrix_full.png"
    fig.savefig(full_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {full_path}")

    # Top-15 most confused bird species sub-matrix
    worst_idx = np.argsort(np.diag(cm_norm))[:15]
    sub_cm = cm_norm[np.ix_(worst_idx, worst_idx)]
    sub_names = [class_names[i] for i in worst_idx]

    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    im = ax.imshow(sub_cm, interpolation="nearest", cmap="YlOrRd", vmin=0.0, vmax=max(50.0, float(sub_cm.max())))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Prediction Rate (%)")
    ax.set_xticks(np.arange(len(sub_names)))
    ax.set_xticklabels(sub_names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(sub_names)))
    ax.set_yticklabels(sub_names, fontsize=8.5)
    for i in range(sub_cm.shape[0]):
        for j in range(sub_cm.shape[1]):
            val = sub_cm[i, j]
            if val >= 3.0:
                ax.text(
                    j,
                    i,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if val > 35.0 else "black",
                )
    ax.set_xlabel("Predicted Bird Species")
    ax.set_ylabel("True Bird Species")
    ax.set_title(f"Top-15 Most Confused Bird Species on CUB-200-2011 ({subtitle})", fontweight="bold")
    fig.tight_layout()
    top_path = figures_dir / "cub200_confusion_matrix_top_confused.png"
    fig.savefig(top_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {top_path}")


def generate_r22_artifacts() -> None:
    root = repository_root()
    fewshot_dir = root / "outputs" / "metrics" / "fewshot"
    cub_metrics_dir = root / "outputs" / "metrics" / "cub200"
    figures_dir = root / "outputs" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    records = load_fewshot_records(fewshot_dir)
    plot_metric_curves(
        records,
        metric_key="top1_accuracy",
        ylabel="Top-1 Accuracy (%)",
        out_path=figures_dir / "fewshot_accuracy_curves.png",
    )
    if any("macro_f1" in r for r in records):
        plot_metric_curves(
            records,
            metric_key="macro_f1",
            ylabel="Macro-F1 Score (%)",
            out_path=figures_dir / "fewshot_macro_f1_curves.png",
        )
    export_summary_tables(records, fewshot_dir)
    plot_cub200_confusion_matrices(fewshot_dir, cub_metrics_dir, figures_dir)


if __name__ == "__main__":
    generate_r22_artifacts()
