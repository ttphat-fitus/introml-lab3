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

from .config import load_yaml, repository_root

DATASET_DISPLAY = {
    "cifar10": "CIFAR-10 (10 classes)",
    "oxford_iiit_pet": "Oxford-IIIT Pet (37 classes)",
    "cub200": "CUB-200-2011 (200 classes)",
}
DATASET_ORDER = ["cifar10", "oxford_iiit_pet", "cub200"]

DEFAULT_PRIMARY_METRICS = {
    "cifar10": "top1_accuracy",
    "oxford_iiit_pet": "mean_per_class_accuracy",
    "cub200": "top1_accuracy",
}
METRIC_DISPLAY = {
    "top1_accuracy": "Top-1 Accuracy",
    "mean_per_class_accuracy": "Mean Per-Class Accuracy",
    "macro_f1": "Macro-F1 Score",
}
METRIC_AXIS_LABEL = {
    "top1_accuracy": "Top-1 Accuracy (%)",
    "mean_per_class_accuracy": "Mean Per-Class Accuracy (%)",
    "macro_f1": "Macro-F1 Score (%)",
}

METHOD_PRIORITY = {
    "baseline": 0,
    "init": 1,
    "mix": 2,
    "zero_shot": 3,
}
ARM_PRIORITY = {
    "linear_probe": 0,
    "text_init_sgd": 0,
    "random_init_sgd": 1,
    "logit_mix": 0,
    "interior_mixture": 0,
    "zero_shot": 0,
}
SHOT_ORDER = [0, 1, 2, 4, 8, 16]

COL_ALIASES = {
    "dataset_name": "dataset",
    "benchmark": "dataset",
    "strategy": "method",
    "variant": "method",
    "mode": "method",
    "approach": "method",
    "branch": "arm",
    "init_arm": "arm",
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


def _default_arm_for_method(method: str) -> str:
    defaults = {
        "zero_shot": "zero_shot",
        "baseline": "linear_probe",
        "init": "text_init_sgd",
        "mix": "logit_mix",
    }
    return defaults.get(method, method)


def _series_label(series_key: tuple[str, str], all_series: list[tuple[str, str]]) -> str:
    method, arm = series_key
    if series_key == ("init", "text_init_sgd"):
        return "Init \u2013 text"
    if series_key == ("init", "random_init_sgd"):
        return "Init \u2013 random"
    if method == "zero_shot":
        return "Zero-Shot"
    if method == "baseline":
        return "Baseline (Linear Probe)"
    if method == "mix":
        mix_arms = [a for m, a in all_series if m == "mix"]
        return "Zero-Shot + Linear Probe Mix" if len(mix_arms) <= 1 else f"Zero-Shot + Linear Probe Mix ({arm})"
    return method if arm == method else f"{method} ({arm})"


def _series_style(series_key: tuple[str, str]) -> dict[str, str | None]:
    method, _ = series_key
    if series_key == ("init", "text_init_sgd"):
        return {"color": "#1f77b4", "marker": "s", "linestyle": "-."}
    if series_key == ("init", "random_init_sgd"):
        return {"color": "#ff7f0e", "marker": "v", "linestyle": ":"}
    if method == "zero_shot":
        return {"color": "#2ca02c", "marker": "D", "linestyle": ":"}
    if method == "baseline":
        return {"color": "#6c757d", "marker": "o", "linestyle": "--"}
    if method == "mix":
        return {"color": "#d62728", "marker": "^", "linestyle": "-"}
    return {"color": None, "marker": "o", "linestyle": "-"}


def load_primary_metrics() -> dict[str, str]:
    protocol_path = repository_root() / "configs" / "fewshot" / "protocol-v1.yaml"
    if protocol_path.is_file():
        cfg = load_yaml("configs/fewshot/protocol-v1.yaml")
        raw = cfg.get("primary_metrics", {})
        if isinstance(raw, dict) and raw:
            merged = dict(DEFAULT_PRIMARY_METRICS)
            merged.update({str(k).lower(): str(v) for k, v in raw.items()})
            return merged
    return dict(DEFAULT_PRIMARY_METRICS)


def load_fewshot_records(fewshot_dir: Path) -> list[dict]:
    primary_csv = fewshot_dir / "fewshot-test.csv"
    if primary_csv.is_file():
        csv_files = [primary_csv]
    else:
        csv_files = [p for p in sorted(fewshot_dir.glob("*.csv")) if not p.name.startswith("fewshot-stats-")]

    if not csv_files:
        raise FileNotFoundError(f"No per-run few-shot CSV found in {fewshot_dir}.")

    dedup: dict[tuple[str, str, str, int, str], dict] = {}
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
                raw_arm = row.get("arm", "").lower()
                arm = raw_arm if raw_arm else _default_arm_for_method(method)
                k = int(float(row["k"]))
                seed = row["seed"]

                parsed = {
                    "dataset": ds,
                    "method": method,
                    "arm": arm,
                    "k": k,
                    "seed": seed,
                    "top1_accuracy": float(row["top1_accuracy"]),
                }
                for opt_metric in ("mean_per_class_accuracy", "macro_f1"):
                    if opt_metric in row and row[opt_metric] != "":
                        parsed[opt_metric] = float(row[opt_metric])

                key = (ds, method, arm, k, seed)
                if key in dedup:
                    raise ValueError(f"Duplicate publication row: {key}")
                dedup[key] = parsed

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


def _ordered_series(records: list[dict]) -> list[tuple[str, str]]:
    present = {(r["method"], r["arm"]) for r in records}
    return sorted(
        present,
        key=lambda item: (
            METHOD_PRIORITY.get(item[0], 99),
            ARM_PRIORITY.get(item[1], 99),
            item[0],
            item[1],
        ),
    )


def plot_metric_curves(
    records: list[dict],
    metric_by_dataset: dict[str, str],
    out_path: Path,
    shared_ylabel: str | None = None,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), sharey=False)
    series_list = _ordered_series(records)

    for idx_ax, (ax, ds_key) in enumerate(zip(axes, DATASET_ORDER)):
        metric_key = metric_by_dataset[ds_key]
        ds_rows = [r for r in records if r["dataset"] == ds_key and metric_key in r]
        if not ds_rows:
            ax.set_title(f"{DATASET_DISPLAY.get(ds_key, ds_key)} (No data)")
            continue

        present_shots = [s for s in SHOT_ORDER if any(r["k"] == s for r in ds_rows)]
        x_pos = np.arange(len(present_shots))

        for series_key in series_list:
            m_key, a_key = series_key
            m_rows = [r for r in ds_rows if r["method"] == m_key and r["arm"] == a_key]
            if not m_rows:
                continue

            means, stds, valid_x = [], [], []
            for idx, s in enumerate(present_shots):
                vals = [r[metric_key] for r in m_rows if r["k"] == s]
                if vals:
                    valid_x.append(idx)
                    means.append(float(np.mean(vals)))
                    stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

            style = _series_style(series_key)
            ax.errorbar(
                valid_x,
                means,
                yerr=stds,
                label=_series_label(series_key, series_list),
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
        if shared_ylabel is None:
            ax.set_ylabel(METRIC_AXIS_LABEL.get(metric_key, metric_key))
        elif idx_ax == 0:
            ax.set_ylabel(shared_ylabel)
        ax.grid(True, linestyle=":", alpha=0.55)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=len(handles), frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def export_summary_tables(records: list[dict], primary_metrics: dict[str, str], fewshot_dir: Path) -> None:
    grouped: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for r in records:
        ds = r["dataset"]
        metric_key = primary_metrics.get(ds, "top1_accuracy")
        if metric_key in r:
            grouped[(ds, r["method"], r["arm"], r["k"])].append(r[metric_key])

    present_shots = [s for s in SHOT_ORDER if any(r["k"] == s for r in records)]
    series_list = _ordered_series(records)

    md_lines = [
        "# Few-shot primary metric summary",
        "",
        "Values are percentages, mean ± sample SD across five support seeds. Zero-shot is one fixed run. CIFAR-10/CUB use top-1 accuracy; Pet uses mean per-class accuracy.",
        "",
        "| Dataset | Primary Metric | Method | " + " | ".join(f"k={s}" for s in present_shots) + " |",
        "| :--- | :--- | :--- | " + " | ".join(":---:" for _ in present_shots) + " |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Few-shot primary classification accuracy (\% $\text{mean} \pm \text{SD}$ over 5 seeds: Top-1 accuracy for CIFAR-10 and CUB-200-2011; mean per-class accuracy for Oxford-IIIT Pet) across shot counts $k$ using frozen \texttt{clip-ViT-B-32}.}",
        r"\label{tab:fewshot_summary}",
        r"\begin{tabular}{lll" + "c" * len(present_shots) + "}",
        r"\toprule",
        r"Dataset & Primary Metric & Method & " + " & ".join(f"$k={s}$" for s in present_shots) + r" \\",
        r"\midrule",
    ]

    for ds_idx, ds_key in enumerate(DATASET_ORDER):
        ds_label = DATASET_DISPLAY.get(ds_key, ds_key)
        metric_key = primary_metrics.get(ds_key, "top1_accuracy")
        metric_label = METRIC_DISPLAY.get(metric_key, metric_key)
        for series_key in series_list:
            m_key, a_key = series_key
            row_cells = []
            for s in present_shots:
                vals = grouped.get((ds_key, m_key, a_key, s), [])
                if vals:
                    mean_v = float(np.mean(vals))
                    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    row_cells.append(f"{mean_v:.2f} (single run)" if m_key == "zero_shot" else f"{mean_v:.2f} ± {std_v:.2f}")
                else:
                    row_cells.append("—")
            s_label = _series_label(series_key, series_list)
            md_lines.append(f"| {ds_label} | {metric_label} | {s_label} | " + " | ".join(row_cells) + " |")
            tex_cells = [c.replace("±", r"$\pm$") for c in row_cells]
            tex_lines.append(f"{ds_label} & {metric_label} & {s_label} & " + " & ".join(tex_cells) + r" \\")
        if ds_idx < len(DATASET_ORDER) - 1:
            tex_lines.append(r"\midrule")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    md_path = fewshot_dir / "summary_table.md"
    tex_path = fewshot_dir / "summary_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Saved Markdown summary table: {md_path}")
    print(f"Saved LaTeX summary table:    {tex_path}")


def _extract_cm_from_json(json_path: Path) -> tuple[np.ndarray | None, list[str], dict]:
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
            return cm, names, data
    return None, [], data


def _format_fewshot_cm_subtitle(data: dict, fallback_stem: str) -> str:
    method = str(data.get("method", "")).lower()
    arm = str(data.get("arm", "")).lower()
    k = data.get("k")
    seed = data.get("seed")
    if arm == "linear_probe" or method == "baseline":
        label = "Baseline Linear Probe"
    elif arm == "text_init_sgd":
        label = "Init \u2013 text"
    elif arm == "random_init_sgd":
        label = "Init \u2013 random"
    elif arm == "logit_mix" or method == "mix":
        label = "Zero-Shot + Linear Probe Mix"
    elif method:
        label = method
    else:
        return fallback_stem

    parts = [label]
    if k is not None and str(k) != "":
        parts.append(f"k={k}")
    if seed is not None and str(seed) != "":
        parts.append(f"seed {seed}")
    return ", ".join(parts)


def _format_zeroshot_cm_subtitle(data: dict, cm: np.ndarray, fallback_stem: str) -> str:
    selected = data.get("selected_strategy", {})
    strategy = (
        (selected.get("strategy_id") if isinstance(selected, dict) else None)
        or data.get("strategy_id")
        or data.get("prompt_strategy")
        or fallback_stem
    )
    n_samples = int(round(float(cm.sum())))
    return f"Zero-Shot ({strategy}, n={n_samples:,})"


def plot_cub200_confusion_matrices(fewshot_dir: Path, cub_metrics_dir: Path, figures_dir: Path) -> None:
    cm: np.ndarray | None = None
    class_names: list[str] = []
    subtitle = ""

    # 1. Prefer R20 few-shot test JSONs under outputs/metrics/fewshot/cub200/test/
    fewshot_cub_test_dir = fewshot_dir / "cub200" / "test"
    if fewshot_cub_test_dir.is_dir():
        test_jsons = sorted(fewshot_cub_test_dir.glob("*.json"))
        preferred = [p for p in test_jsons if p.name == "linear_probe_k16_s0.json"]
        for candidate in (preferred + test_jsons):
            cm, class_names, payload = _extract_cm_from_json(candidate)
            if cm is not None:
                subtitle = _format_fewshot_cm_subtitle(payload, candidate.stem)
                break

    # 2. Fall back to R12 final zero-shot test JSON under outputs/metrics/cub200/
    if cm is None:
        json_candidates = sorted(cub_metrics_dir.glob("*final*.json"), key=lambda p: p.stat().st_mtime)
        for candidate in reversed(json_candidates):
            cm, class_names, payload = _extract_cm_from_json(candidate)
            if cm is not None:
                subtitle = _format_zeroshot_cm_subtitle(payload, cm, candidate.stem)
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
    ax.set_title(f"CUB-200-2011 Full Confusion Matrix ({subtitle})", fontweight="bold")
    fig.tight_layout()
    full_path = figures_dir / "cub200_confusion_matrix_full.png"
    fig.savefig(full_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {full_path}")

    # Top-15 most confused bird species sub-matrix (largest off-diagonal confusion rates)
    off_diag = cm_norm.copy()
    np.fill_diagonal(off_diag, -1.0)
    flat_order = np.argsort(off_diag.ravel())[::-1]
    confused_idx: list[int] = []
    for flat_i in flat_order:
        r, c = divmod(int(flat_i), off_diag.shape[1])
        if off_diag[r, c] <= 0:
            break
        for cls_i in (r, c):
            if cls_i not in confused_idx:
                confused_idx.append(cls_i)
                if len(confused_idx) == 15:
                    break
        if len(confused_idx) == 15:
            break

    sub_cm = cm_norm[np.ix_(confused_idx, confused_idx)]
    sub_names = [class_names[i] for i in confused_idx]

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

    primary_metrics = load_primary_metrics()
    from .publication import checked_inputs
    checked_inputs(root)
    records = load_fewshot_records(fewshot_dir)

    plot_metric_curves(
        records,
        metric_by_dataset=primary_metrics,
        out_path=figures_dir / "fewshot_accuracy_curves.png",
        shared_ylabel=None,
    )
    if any("macro_f1" in r for r in records):
        plot_metric_curves(
            records,
            metric_by_dataset={ds: "macro_f1" for ds in DATASET_ORDER},
            out_path=figures_dir / "fewshot_macro_f1_curves.png",
            shared_ylabel="Macro-F1 Score (%)",
        )
    export_summary_tables(records, primary_metrics, fewshot_dir)
    plot_cub200_confusion_matrices(fewshot_dir, cub_metrics_dir, figures_dir)


if __name__ == "__main__":
    generate_r22_artifacts()
