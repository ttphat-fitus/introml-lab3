"""Rebuild report-only CUB figures from verified predictions and original images.

Run from the repository root: python -m clip_lab.report_figures --cub-root PATH
PATH contains images.txt, train_test_split.txt and images/. No model is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from clip_lab.predictions import pair_predictions
from clip_lab.publication import checked_inputs, example_index


# Display names follow standard English bird names. Stored class names (from the CUB
# folder names) drop hyphens and apostrophes; the data and provenance keep them as is.
_NAME_OVERRIDES = {
    "Chuck will Widow": "Chuck-will's-widow",
    "Whip poor Will": "Whip-poor-will",
    "Western Wood Pewee": "Western Wood-Pewee",
    "Gray crowned Rosy Finch": "Gray-crowned Rosy-Finch",
    "Forsters Tern": "Forster's Tern",
    "Le Conte Sparrow": "Le Conte's Sparrow",
    "Nelson Sharp tailed Sparrow": "Nelson's Sharp-tailed Sparrow",
}
_POSSESSIVE = {"Anna", "Baird", "Bewick", "Brandt", "Brewer", "Clark", "Harris", "Heermann",
               "Henslow", "Lincoln", "Scott", "Swainson", "Wilson"}


def display_name(name):
    """Return the standard English form of a stored CUB class name for figures and tables."""
    if name in _NAME_OVERRIDES:
        return _NAME_OVERRIDES[name]
    words = name.split(" ")
    if words[0] in _POSSESSIVE:
        words[0] += "'s"
    out = [words[0]]
    for word in words[1:]:
        # A lower-case word was hyphen-joined to the previous one (e.g. "Black footed").
        if word[:1].islower():
            out[-1] += "-" + word
        else:
            out.append(word)
    return " ".join(out)


def cub_evidence(root):
    _, _, records = checked_inputs(root)
    examples = example_index(root, records)
    base_path, base = records["cub200", "linear_probe", "16", "0"]
    mix_path, mix = records["cub200", "logit_mix", "16", "0"]
    paired = pair_predictions(base, mix, base_path.parent, mix_path.parent)
    size = len(paired["class_names"])
    matrices = []
    for key, run in (("left_predictions", base), ("right_predictions", mix)):
        matrix = np.zeros((size, size), dtype=int)
        np.add.at(matrix, (paired["y_true"], paired[key]), 1)
        if not np.array_equal(matrix, run["metrics"]["confusion_matrix"]):
            raise ValueError("Stored confusion matrix differs from paired predictions")
        matrices.append(matrix)
    return examples, paired["class_names"], matrices


def species_table(root):
    _, names, (left, right) = cub_evidence(root)
    counts = left.sum(axis=1)
    deltas = (right.diagonal() - left.diagonal()) / counts
    # Stable class-index tie-break, independent of numpy's sort implementation.
    gains = sorted(range(len(names)), key=lambda i: (-deltas[i], i))[:3]
    losses = sorted(range(len(names)), key=lambda i: (deltas[i], i))[:3]
    rows = [r"\begin{table}[t]", r"\centering\footnotesize",
            r"\caption{Largest per-class recall changes on CUB at $k=16$, seed~0 (\%). LP: linear probe. Ties use class index.}",
            r"\label{tab:cub-species}", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{@{}p{0.40\columnwidth}rrrr@{}}", r"\toprule",
            r"Class & $N$ & LP & Mix & $\Delta$ (pp) \\", r"\midrule"]
    for i in gains + losses:
        rows.append(f"{display_name(names[i])} & {counts[i]} & {100*left[i,i]/counts[i]:.2f} & "
                    f"{100*right[i,i]/counts[i]:.2f} & {100*deltas[i]:+.2f} " + r"\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def accuracy_curve(root, destination):
    import csv
    with (root / "outputs/metrics/fewshot/fewshot-test.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 7.2))
    arms = [("linear_probe", "LP", "#666666"), ("text_init_sgd", "Text-init", "#0072B2"),
            ("random_init_sgd", "Random-init", "#E69F00"), ("logit_mix", "Logit mix", "#D55E00")]
    for ax, dataset, title in zip(axes, ("cifar10", "oxford_iiit_pet", "cub200"), ("CIFAR-10", "Oxford-IIIT Pet", "CUB-200-2011")):
        metric = "mean_per_class_accuracy" if dataset == "oxford_iiit_pet" else "top1_accuracy"
        subset = [r for r in rows if r["dataset"] == dataset]
        zero = float(next(r[metric] for r in subset if r["arm"] == "zero_shot"))*100
        for arm, label, color in arms:
            values = [[float(r[metric])*100 for r in subset if r["arm"] == arm and r["k"] == str(k)] for k in (1,2,4,8,16)]
            ax.errorbar(range(5), [np.mean(v) for v in values], yerr=[np.std(v,ddof=1) for v in values], label=label, color=color, marker="o", markersize=3, capsize=3)
        ax.axhline(zero, color="#009E73", linestyle="--", label="Zero-shot")
        ax.set_xticks(range(5), (1,2,4,8,16))
        ax.set_ylabel("MPCA (%)" if dataset == "oxford_iiit_pet" else "Top-1 (%)", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Examples per class (k)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(destination, dpi=300)
    plt.close(fig)


def confusion_figure(root, destination):
    """Draw the paired CUB confusion figure; return the selected class names."""
    examples, names, (left, right) = cub_evidence(root)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    normalized = [100 * matrix / matrix.sum(axis=1, keepdims=True) for matrix in (left, right)]
    off = normalized[0].copy()
    np.fill_diagonal(off, -1)
    selected = []
    for flat in sorted(range(off.size), key=lambda i: (-off.flat[i], i)):
        r, c = divmod(flat, len(names))
        if off[r, c] <= 0:
            break
        for i in (r, c):
            if i not in selected and len(selected) < 15:
                selected.append(i)
        if len(selected) == 15:
            break
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), layout="constrained")
    for ax, matrix, title in zip(axes, normalized, ("Linear probe", "Logit mix")):
        sub = matrix[np.ix_(selected, selected)]
        im = ax.imshow(sub, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(15), [str(i+1) for i in range(15)], fontsize=8.5)
        row_labels = ([f"{j+1}. {display_name(names[i])}" for j, i in enumerate(selected)]
                      if title == "Linear probe" else [str(j+1) for j in range(15)])
        ax.set_yticks(range(15), row_labels, fontsize=10)
        ax.set(xlabel="Predicted class index", ylabel="True class", title=title)
        for r, c in np.ndindex(sub.shape):
            if sub[r, c] >= 5:
                ax.text(c, r, f"{sub[r,c]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if sub[r,c] > 55 else "black")
    fig.colorbar(im, ax=axes, shrink=.65, label="Full-row prediction rate (%)")
    fig.savefig(destination, dpi=220)
    plt.close(fig)
    return [names[i] for i in selected]


def split_example_rows(directory):
    """Crop the two 8-example figures into 8 two-example rows for one-column layout.

    Only white margins are removed; panel images and labels keep their pixels and scale.
    """
    directory = Path(directory)
    outputs = []
    for page in "ab":
        source = np.asarray(Image.open(directory / f"figures/cub200_verified_examples_{page}.png").convert("RGB"))
        ink = (source < 245).any(axis=2)
        half = source.shape[1] // 2
        bounds = []
        for part in (ink[:, :half], ink[:, half:]):
            cols = np.flatnonzero(part.any(axis=0))
            bounds.append((cols[0], cols[-1] + 1))
        bounds[1] = (bounds[1][0] + half, bounds[1][1] + half)
        line = ink.any(axis=1)
        starts = np.flatnonzero(line & ~np.r_[False, line[:-1]])
        ends = np.flatnonzero(line & ~np.r_[line[1:], False]) + 1
        # Group text and image runs into the four example rows separated by wide white gaps.
        rows, current = [], [starts[0], ends[0]]
        for start, end in zip(starts[1:], ends[1:]):
            if start - current[1] > 60:
                rows.append(current)
                current = [start, end]
            else:
                current[1] = end
        rows.append(current)
        if len(rows) != 4:
            raise ValueError(f"Expected 4 example rows in figure {page}, found {len(rows)}")
        gap, pad = 40, 12
        for top, bottom in rows:
            cells = [source[top:bottom, a:b] for a, b in bounds]
            height = bottom - top + 2 * pad
            width = sum(c.shape[1] for c in cells) + gap
            canvas = np.full((height, width, 3), 255, dtype=np.uint8)
            canvas[pad:pad + cells[0].shape[0], :cells[0].shape[1]] = cells[0]
            canvas[pad:pad + cells[1].shape[0], cells[0].shape[1] + gap:] = cells[1]
            outputs.append(canvas)
    # Pad to one common width so every row is shown at the same scale.
    width = max(canvas.shape[1] for canvas in outputs)
    outputs = [np.pad(c, ((0, 0), (0, width - c.shape[1]), (0, 0)), constant_values=255) for c in outputs]
    for index, canvas in enumerate(outputs, start=1):
        Image.fromarray(canvas).save(directory / f"figures/cub200_examples_row{index}.png", dpi=(220, 220))
    return len(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cub-root", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    directory = root / "docs/reports"
    examples, names, (left, right) = cub_evidence(root)
    # Cross-check actual filenames, labels and official held-out membership.
    image_ids = dict(line.split(maxsplit=1) for line in (args.cub_root / "images.txt").read_text().splitlines())
    official_split = dict(line.split() for line in (args.cub_root / "train_test_split.txt").read_text().splitlines())
    labels = dict(line.split() for line in (args.cub_root / "image_class_labels.txt").read_text().splitlines())
    by_name = {name: image_id for image_id, name in image_ids.items()}
    provenance = []
    for row in examples:
        relative = row["sample_id"].split(":", 1)[1] + ".jpg"
        image_id = by_name[relative]
        if official_split[image_id] != "0" or names[int(labels[image_id])-1] != row["truth"]:
            raise ValueError(f"Wrong official test membership or class: {relative}")
        path = args.cub_root / "images" / relative
        provenance.append({"sample_id": row["sample_id"], "official_image_id": image_id,
                           "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "path": relative})

    selected_names = confusion_figure(root, directory / "figures/cub200_confusion_comparison.png")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    outcome = {"recovered": "Recovered", "regressed": "Regressed", "both_wrong": "Both wrong"}
    for page in range(2):
        fig, axes = plt.subplots(4, 2, figsize=(8, 9.3))
        for offset, ax in enumerate(axes.flat):
            index = page * 8 + offset
            row, source = examples[index], provenance[index]
            with Image.open(args.cub_root / "images" / source["path"]) as image:
                # Letterboxing keeps the complete image; no bird crop or enhancement.
                canvas = ImageOps.pad(image.convert("RGB"), (600, 230), color="white")
                ax.imshow(canvas)
            ax.axis("off")
            short_id = source["path"].rsplit("/", 1)[-1].rsplit("_", 2)[-2:]
            ax.set_title(f"{index+1}. {outcome[row['category']]} | {'_'.join(short_id).removesuffix('.jpg')}",
                         fontsize=9, loc="left", pad=2)
            lines = [f"GT: {display_name(row['truth'])}", f"LP: {display_name(row['linear_probe'])}",
                     f"Mix: {display_name(row['logit_mix'])}"]
            ax.text(0, -.03, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=9)
        fig.subplots_adjust(left=.03, right=.99, top=.97, bottom=.07, hspace=.85, wspace=.12)
        fig.savefig(directory / f"figures/cub200_verified_examples_{'ab'[page]}.png", dpi=220)
        plt.close(fig)
    split_example_rows(directory)
    (directory / "tables/cub-species.tex").write_text(species_table(root))
    metadata = {"dataset_source": "https://data.caltech.edu/records/65de6-vp158",
                "archive_md5": "97eceeb196236b17998738112f37df78",
                "k": 16, "seed": 0, "freeze_sha256": examples[0]["freeze_sha256"],
                "sampling": "First stable IDs: 6 recovered, 5 regressed, 5 both wrong",
                "confusion_classes": selected_names, "images": provenance}
    (directory / "figure-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Built paired confusion figure, 16 verified image examples, species table and provenance.")


if __name__ == "__main__":
    main()
