"""Render publication tables from the frozen few-shot, statistics and ablation outputs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


FEWSHOT = Path("outputs/metrics/fewshot")
TEST = FEWSHOT / "fewshot-test.csv"
STATS_CONFIG = FEWSHOT / "fewshot-stats-config.json"
BOOTSTRAP = FEWSHOT / "fewshot-stats-rows.csv"
PER_SEED = FEWSHOT / "fewshot-stats-per-seed.csv"
SUMMARY = FEWSHOT / "fewshot-stats-summary.csv"
ABLATION = Path("outputs/metrics/ablation/ablation-summary.csv")
ABLATION_CONFIG = ABLATION.with_name("ablation-config.json")
SPECIES = Path("outputs/metrics/cub200/per_class_comparison_200.csv")
ARTIFACT = FEWSHOT / "r24-results-tables.md"

DATASETS = {"cifar10": "CIFAR-10", "oxford_iiit_pet": "Oxford-IIIT Pet", "cub200": "CUB-200-2011"}
METRICS = {"top1_accuracy": "top-1 accuracy", "mean_per_class_accuracy": "mean per-class accuracy"}
ARMS = {
    "zero_shot": "Zero-shot",
    "linear_probe": "Linear probe",
    "text_init_sgd": "Text-init SGD",
    "random_init_sgd": "Random-init SGD",
    "logit_mix": "Logit mix",
}
H1 = ("random_init_sgd", "text_init_sgd")
H2 = (("linear_probe", "logit_mix"), ("zero_shot", "logit_mix"))


def read_csv(root, path):
    with (root / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_stats_csv(root, path, primary_metrics):
    rows = read_csv(root, path)
    for row in rows:
        dataset = row.get("dataset")
        metric = row.get("metric")
        expected = primary_metrics.get(dataset)
        if expected is None or metric != expected:
            raise ValueError(f"{path.as_posix()}: dataset {dataset!r} has metric {metric!r}, expected {expected!r}")
    return rows


def read_json(root, path):
    return json.loads((root / path).read_text(encoding="utf-8"))


def index_rows(rows, *columns):
    indexed = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in indexed:
            raise ValueError(f"Duplicate row for {columns}: {key}")
        indexed[key] = row
    return indexed


def group_scores(rows, primary_metrics):
    """Group scores by dataset, arm and k, retaining the individual seeds."""
    scores = defaultdict(dict)
    for (dataset, arm, k, seed), row in index_rows(rows, "dataset", "arm", "k", "seed").items():
        scores[dataset, arm, k][seed] = float(row[primary_metrics[dataset]])
    return scores


def checked_values(by_seed, seeds):
    if by_seed.keys() != set(seeds):
        raise ValueError(f"Expected seeds {seeds}, found {sorted(by_seed)}")
    return [by_seed[seed] for seed in seeds]


def percent(fraction):
    return f"{100 * float(fraction):.2f}%"


def pp(delta):
    return f"{100 * float(delta):+.2f} pp"


def interval(low, high, format_value):
    if low == high == "":
        return "—"
    return f"[{format_value(low)}, {format_value(high)}]"


def delta_interval(row):
    return interval(row["delta_seed_ci_low"], row["delta_seed_ci_high"], pp)


def verdict(low, high, in_favour, against):
    if low > 0 and in_favour >= 4:
        return "helps"
    if high < 0 and against >= 4:
        return "hurts"
    return "no clear effect"


def markdown_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def sourced(caption, sources, *tables):
    source_list = ", ".join(f"`{path.as_posix()}`" for path in sources)
    return "\n\n".join((caption, *tables, f"Source: {source_list}."))


def delta_metric_note(primary_metrics):
    datasets_by_metric = defaultdict(list)
    for dataset, metric in primary_metrics.items():
        datasets_by_metric[metric].append(DATASETS[dataset])
    clauses = [f"{METRICS[metric]} for {' and '.join(datasets)}"
               for metric, datasets in datasets_by_metric.items()]
    return f"Δ uses {' and '.join(clauses)} (primary metrics in `configs/fewshot/protocol-v1.yaml`)."


def main_table(dataset, metric, ks, seeds, scores, bootstrap, summary):
    zero = scores[dataset, "zero_shot", "0"]
    zero_score, = checked_values(zero, ("",))
    bounds = bootstrap[dataset, "zero_shot", "0", "", metric]
    zero_cell = f"{percent(zero_score)}<br>Bootstrap {interval(bounds['low'], bounds['high'], percent)}"
    rows = [[ARMS["zero_shot"], zero_cell, *(["—"] * len(ks))]]
    for arm in list(ARMS)[1:]:
        cells = [ARMS[arm], "—"]
        for k in ks:
            values = checked_values(scores[dataset, arm, k], seeds)
            stats = summary[dataset, k, "", arm, metric]
            seed_ci = interval(stats["other_seed_ci_low"], stats["other_seed_ci_high"], percent)
            boots = [bootstrap[dataset, arm, k, seed, metric] for seed in seeds]
            envelope = interval(min(float(row["low"]) for row in boots),
                                max(float(row["high"]) for row in boots), percent)
            cells.append(f"{percent(np.mean(values))} ± {percent(np.std(values, ddof=1))}"
                         f"<br>Seed {seed_ci}<br>Bootstrap span {envelope}")
        rows.append(cells)
    return markdown_table(["Arm", "k=0", *(f"k={k}" for k in ks)], rows)


def comparison_tables(metrics, ks, seeds, summary, per_seed, confidence):
    headers = ["Dataset", "Metric", "k", "Contrast", "Mean Δ", f"Seed {confidence} CI",
               "Seeds other better", "Seeds Holm-significant in favour", "Max Holm p"]
    h1_rows, h2_rows, verdict_rows, gap_rows = [], [], [], []
    for dataset, metric in metrics.items():
        labels = [DATASETS[dataset], METRICS[metric]]
        for k in ks:
            verdict_row = [*labels, k]
            for reference, other in (H1, *H2):
                key = (dataset, k, reference, other, metric)
                stats = summary[key]
                runs = [per_seed[(*key, seed)] for seed in seeds]
                max_p = max(float(run["mcnemar_p_holm"]) for run in runs)
                against = sum(run["significant_holm"] == "True" and float(run["delta"]) < 0 for run in runs)
                better = int(stats["seeds_significant_other_better"])
                n = stats["n_seeds"]
                contrast = f"{ARMS[other]} − {ARMS[reference]}"
                rows = h1_rows if (reference, other) == H1 else h2_rows
                rows.append([*labels, k, contrast, pp(stats["mean_delta"]), delta_interval(stats),
                             f"{stats['seeds_other_better']}/{n}", f"{better}/{n}", f"{max_p:.2e}"])
                verdict_row.append(verdict(float(stats["delta_seed_ci_low"]),
                                           float(stats["delta_seed_ci_high"]), better, against))
            verdict_rows.append(verdict_row)
            gap_rows.append([*labels, k, *(pp(summary[dataset, k, "zero_shot", arm, metric]["mean_delta"])
                                            for arm in ("linear_probe", "logit_mix"))])

    pair_sources = (SUMMARY, PER_SEED, STATS_CONFIG)
    metric_note = delta_metric_note(metrics)
    pair_note = (f"Δ is other − reference. {metric_note} Seed CIs are Student-t intervals. "
                 "Exact two-sided McNemar tests use paired per-image top-1 correctness, with Holm correction "
                 "within each dataset. Direction uses the primary-metric Δ. "
                 "A displayed zero p-value reflects numerical underflow in the source.")
    return {
        "h1": sourced(f"**H1. Text-init vs random-init.** {pair_note}", pair_sources,
                      markdown_table(headers, h1_rows)),
        "h2": sourced(f"**H2. Mix vs linear probe and zero-shot.** {pair_note}", pair_sources,
                      markdown_table(headers, h2_rows)),
        "verdict": sourced(
            f"**Verdict by dataset and shot count.** {metric_note} Helps requires a seed {confidence} CI strictly above "
            "zero and at least 4/5 Holm-significant seeds with positive Δ. Hurts requires a CI strictly "
            "below zero and at least 4/5 Holm-significant seeds with negative Δ. All other cells are "
            "classified as no clear effect.", pair_sources,
            markdown_table(["Dataset", "Metric", "k", "Text-init vs random-init", "Mix vs linear probe",
                            "Mix vs zero-shot"], verdict_rows)),
        "gap": sourced(f"**Low-shot gap.** Mean differences from the zero-shot endpoint. {metric_note}", (SUMMARY,),
                       markdown_table(["Dataset", "Metric", "k", "Linear probe − zero-shot", "Mix − zero-shot"],
                                      gap_rows)),
    }


def ablation_table(root, metrics, ks):
    config = read_json(root, ABLATION_CONFIG)
    stats = index_rows(read_stats_csv(root, ABLATION, metrics),
                       "dataset", "component", "full_arm", "ablated_arm", "k", "metric")
    confidence = f"{config['confidence']:.0%}"
    rows = []
    for dataset, metric in metrics.items():
        for component, full, ablated, _ in config["ablations"]:
            for k in ("0",) if full == "zero_shot" else ks:
                row = stats[dataset, component, full, ablated, k, metric]
                n = row["n_seeds"]
                rows.append([DATASETS[dataset], METRICS[metric], f"`{component}`", ARMS[full], k, pp(row["mean_delta"]),
                             delta_interval(row), f"{row['seeds_full_better']}/{n}",
                             f"{row['seeds_significant_holm']}/{n}"])
    return sourced(
        f"**Component ablations.** Δ is ablated − full. {delta_metric_note(metrics)} The zero-shot prompt comparison "
        "has one paired run and no seed CI. The ablation analysis applies Holm within each dataset across the ablation "
        "comparisons, with a separate family for the linear-probe control. The main analysis uses the few-shot "
        "method comparisons as its family within each dataset.", (ABLATION, ABLATION_CONFIG),
        markdown_table(["Dataset", "Metric", "Component", "Full arm", "k", "Mean Δ", f"Seed {confidence} CI",
                        "Runs full better", "Runs Holm-significant"], rows))


def species_tables(root):
    rows = read_csv(root, SPECIES)
    gains = sorted((row for row in rows if float(row["delta_pp"]) > 0),
                   key=lambda row: (-float(row["delta_pp"]), int(row["rank"])))
    losses = sorted((row for row in rows if float(row["delta_pp"]) < 0),
                    key=lambda row: (float(row["delta_pp"]), -int(row["rank"])))
    counts = [len(gains), len(rows) - len(gains) - len(losses), len(losses)]
    extremes = [
        [label, row["species"], row["test_count"], f"{float(row['baseline_acc_pct']):.2f}%",
         f"{float(row['mix_acc_pct']):.2f}%", f"{float(row['delta_pp']):+.2f} pp"]
        for label, group in (("Gain", gains), ("Loss", losses)) for row in group[:5]
    ]
    source = f"`{SPECIES.as_posix()}`."
    metric_note = "Per-species top-1 accuracy (per-class recall) on CUB-200-2011 at k = 16 on a separate seed-42 draw."
    return "\n\n".join((
        f"**Historical exploratory CUB species outcomes.** {metric_note} Mix relative to the linear probe.",
        markdown_table(["Outcome", "Species", "Share"],
                       [[label, count, percent(count / len(rows))]
                        for label, count in zip(("Improved", "Unchanged", "Degraded"), counts)]),
        f"Source: {source}",
        f"**Historical exploratory species gains and losses.** {metric_note}",
        markdown_table(["Group", "Species", "Test count", "Linear probe", "Mix", "Δ"], extremes),
        f"Source: {source}",
    ))


def render_tables(root):
    from .publication import checked_inputs
    _, _, records = checked_inputs(root)
    config = read_json(root, STATS_CONFIG)
    metrics = config["primary_metrics"]
    freezes = [FEWSHOT / dataset / "selection/freeze.json" for dataset in metrics]
    protocols = [read_json(root, path)["protocol"] for path in freezes]
    protocol = protocols[0]
    fields = ("split_seed", "k_values", "seeds", "primary_metrics")
    if any(item[field] != protocol[field] for item in protocols for field in fields):
        raise ValueError("Frozen protocols disagree on the shared design")
    if protocol["primary_metrics"] != metrics:
        raise ValueError("R19 primary metrics disagree with the frozen protocol")
    ks, seeds = (tuple(map(str, protocol[field])) for field in ("k_values", "seeds"))
    confidence = f"{config['confidence']:.0%}"
    scores = group_scores(read_csv(root, TEST), metrics)
    bootstrap = index_rows(read_stats_csv(root, BOOTSTRAP, metrics), "dataset", "arm", "k", "seed", "metric")
    keys = ("dataset", "k", "reference", "other", "metric")
    summary = index_rows(read_stats_csv(root, SUMMARY, metrics), *keys)
    per_seed = index_rows(read_stats_csv(root, PER_SEED, metrics), *keys, "seed")
    tables = {}
    for (dataset, metric), freeze in zip(metrics.items(), freezes):
        tables[f"main-{dataset}"] = sourced(
            f"**{DATASETS[dataset]} — {METRICS[metric]}.** Few-shot cells give mean ± sample SD over "
            f"{len(seeds)} seeds and a {confidence} Student-t seed CI. Bootstrap is the {confidence} "
            f"percentile CI based on {config['n_resamples']:,} test-image resamples per run. The few-shot "
            "bootstrap span runs from the smallest lower bound to the largest upper bound across seeds. "
            f"The validation split seed is {protocol['split_seed']}.",
            (TEST, BOOTSTRAP, SUMMARY, STATS_CONFIG, freeze),
            main_table(dataset, metric, ks, seeds, scores, bootstrap, summary))
    tables.update(comparison_tables(metrics, ks, seeds, summary, per_seed, confidence))
    tables["ablation"] = ablation_table(root, metrics, ks)
    tables["r23"] = species_tables(root)
    from .publication import pet_diagnostic, example_index
    pet = pet_diagnostic(root)
    tables["pet-selection"] = sourced(
        "**Pet selected initialization settings and validation MPCA.** Scores are means over five seeds; the pooled objective gives both initialization arms equal weight.",
        (FEWSHOT / "oxford_iiit_pet/selection/freeze.json", FEWSHOT / "oxford_iiit_pet/selection/selection.json"),
        markdown_table(["k", "lr", "lambda", "Updates", "Text validation", "Random validation", "Pooled validation"],
                       [[r["k"], r["learning_rate"], r["lambda"], r["steps"], percent(r["text_init_sgd"]),
                         percent(r["random_init_sgd"]), percent(r["pooled_validation_mpca"])] for r in pet]))
    examples = example_index(root, records)
    tables["r20-examples"] = sourced(
        "**Paired main-grid examples.** CUB-200-2011, k=16, support seed 0. First IDs in lexical order within six recovered, five regressed and five jointly wrong cases; this is a descriptive sample, not a prevalence estimate. Ground truth and both predictions are verified from paired sidecars. The IEEE report includes the corresponding original-image panels and source hashes. No causal visual annotation is inferred from prediction records.",
        (Path("outputs/metrics/publication/cub200-examples.json"),),
        markdown_table(["Outcome", "Sample ID", "Truth", "Linear probe", "Mix"],
                       [[r["category"], r["sample_id"], r["truth"], r["linear_probe"], r["logit_mix"]] for r in examples]))
    return tables


def replace_blocks(report, tables):
    """Validate all marker pairs before substituting any table."""
    lines = report.splitlines(keepends=True)
    markers = defaultdict(list)
    for index, line in enumerate(lines):
        markers[line.rstrip("\r\n")].append(index)
    spans = []
    for name, table in tables.items():
        begin, end = (markers[f"<!-- {edge} R24:{name} -->"] for edge in ("BEGIN", "END"))
        if len(begin) != 1 or len(end) != 1:
            raise ValueError(f"R24:{name} requires exactly one BEGIN and one END marker "
                             f"(found {len(begin)} BEGIN and {len(end)} END)")
        if begin[0] >= end[0]:
            raise ValueError(f"Reversed markers for R24:{name}")
        spans.append((begin[0], end[0], table))
    previous_begin = len(lines)
    for begin, end, table in sorted(spans, reverse=True):
        if end >= previous_begin:
            raise ValueError("Overlapping R24 marker blocks")
        newline = "\r\n" if lines[begin].endswith("\r\n") else "\n"
        lines[begin + 1:end] = [newline + table.replace("\n", newline) + newline * 2]
        previous_begin = begin
    return "".join(lines)


def artifact_text(tables):
    sources = sorted({path for table in tables.values() for line in table.splitlines()
                      if line.startswith("Source: ") for path in line.split("`")[1::2]})
    blocks = ["# Few-shot results tables", *tables.values(), "## Sources",
              "\n".join(f"- `{source}`" for source in sources)]
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--update-report", type=Path, metavar="REPORT")
    modes.add_argument("--check", type=Path, metavar="REPORT")
    args = parser.parse_args()
    try:
        tables = render_tables(Path.cwd())
        report_path = args.update_report or args.check
        if report_path:
            report = report_path.read_bytes().decode("utf-8")
            updated = replace_blocks(report, tables)
            if args.check:
                if updated != report:
                    parser.exit(1, f"R24 tables are out of date in {report_path}\n")
                return
            report_path.write_bytes(updated.encode("utf-8"))
        ARTIFACT.write_text(artifact_text(tables), encoding="utf-8", newline="\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Could not render R24 tables: {exc}\n")


if __name__ == "__main__":
    main()
