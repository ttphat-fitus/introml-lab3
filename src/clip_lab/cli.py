"""Command-line entry points for reproducible benchmark runs."""

from __future__ import annotations

import argparse
import json
import sys

from .config import ConfigurationError
from .evaluate import run_baseline, run_final_comparison, select_prompt_strategy
from .reporting import create_report_artifacts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clip-eval", description="Run the Lab 03 CLIP prompt study")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline = subparsers.add_parser("baseline", help="Run the paper-aligned project baseline")
    baseline.add_argument("--config", required=True, help="Dataset YAML under configs/eval")
    baseline.add_argument("--split", choices=("validation", "test"), default="validation")
    baseline.add_argument("--batch-size", type=int, default=64)

    select = subparsers.add_parser("select", help="Select a candidate prompt using validation data only")
    select.add_argument("--config", required=True, help="Dataset YAML under configs/eval")
    select.add_argument("--batch-size", type=int, default=64)

    final = subparsers.add_parser("final", help="Compare the frozen prompt and baseline on the official test split")
    final.add_argument("--config", required=True, help="Dataset YAML under configs/eval")
    final.add_argument("--selection", required=True, help="JSON emitted by `clip-eval select`")
    final.add_argument("--batch-size", type=int, default=64)

    report = subparsers.add_parser("report", help="Create comparison CSVs and a figure from final test results")
    report.add_argument("--results", nargs="+", required=True, help="Final comparison JSON files")
    report.add_argument("--output-dir", help="Output root; defaults to outputs/")

    fewshot = subparsers.add_parser(
        "fewshot", help="Frozen few-shot test grid (hyperparameters selected on validation only)",
        description="Select on validation once per dataset, freeze, then score each test cell once. "
                    "Filters only restrict test cells. k=0 adds one zero-shot cell per dataset regardless "
                    "of --seeds/--methods; the init method emits two result rows (text/random init).")
    fewshot.add_argument("--config", default="configs/experiments/fewshot.yaml")
    fewshot.add_argument("--datasets", nargs="+")
    fewshot.add_argument("--k", nargs="+", type=int)
    fewshot.add_argument("--seeds", nargs="+", type=int)
    fewshot.add_argument("--methods", nargs="+")
    fewshot.add_argument("--dry-run", action="store_true", help="Print the grid and status; load nothing")
    fewshot.add_argument("--force", action="store_true", help="Recompute cells that already have results")
    fewshot.add_argument("--cache-root", help="R13 feature cache root")
    fewshot.add_argument("--output-dir", help="Defaults to output_dir in the config")
    fewshot.add_argument("--batch-size", type=int, default=64)

    stats = subparsers.add_parser(
        "stats", help="R19: bootstrap CIs and paired McNemar tests from saved per-example predictions",
        description="Reads existing result JSONs and their .predictions.jsonl sidecars; loads no model or data.")
    stats_kind = stats.add_subparsers(dest="stats_kind", required=True)
    stats_fewshot = stats_kind.add_parser("fewshot", help="Statistics over the frozen few-shot test grid (R20)")
    stats_fewshot.add_argument("--results-dir", default="outputs/metrics/fewshot")
    stats_fewshot.add_argument("--datasets", nargs="+")
    stats_fewshot.add_argument("--output-dir", help="Defaults to --results-dir")
    stats_prompts = stats_kind.add_parser("prompts", help="Paired prompt comparisons (clip-eval final / R05 results)")
    stats_prompts.add_argument("--results", nargs="+", required=True, help="Result JSON files")
    stats_prompts.add_argument("--output", default="outputs/metrics/prompt-stats.csv")
    stats_ablation = stats_kind.add_parser(
        "ablation", help="R21: remove one component of the few-shot improvement at a time",
        description="Paired comparisons of the full method (R20 grid) against each ablation. Delta = ablated - full. "
                    "Variants whose directory is missing are skipped and noted in the outputs.")
    stats_ablation.add_argument("--full-dir", default="outputs/metrics/fewshot", help="R20 few-shot results")
    stats_ablation.add_argument("--variant", action="append", default=[], metavar="NAME=DIR",
                                help="Ablation rerun directory, e.g. single_prompt=outputs/metrics/ablation/single_prompt")
    stats_ablation.add_argument("--datasets", nargs="+")
    stats_ablation.add_argument("--output-dir", default="outputs/metrics/ablation")
    for sub in (stats_fewshot, stats_prompts, stats_ablation):
        sub.add_argument("--n-resamples", type=int, default=10_000)
        sub.add_argument("--confidence", type=float, default=0.95)
        sub.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed")
        sub.add_argument("--alpha", type=float, default=0.05, help="Significance level after Holm correction")
        sub.add_argument("--protocol", default="configs/fewshot/protocol-v1.yaml",
                         help="Source of the primary metric per dataset")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "baseline":
            path = run_baseline(args.config, args.split, args.batch_size)
        elif args.command == "select":
            path = select_prompt_strategy(args.config, args.batch_size)
        elif args.command == "final":
            path = run_final_comparison(args.config, args.selection, args.batch_size)
        elif args.command == "fewshot":
            from .fewshot.runner import run_fewshot
            path = run_fewshot(args.config, datasets=args.datasets, k=args.k, seeds=args.seeds,
                               methods=args.methods, dry_run=args.dry_run, force=args.force,
                               cache_root=args.cache_root, output_dir=args.output_dir,
                               batch_size=args.batch_size, argv=sys.argv[1:] if argv is None else argv)
            if path is not None:
                print(path)
            return 0
        elif args.command == "stats":
            from .statistics import ablation_statistics, fewshot_statistics, prompt_statistics
            common = {"protocol_path": args.protocol, "n_resamples": args.n_resamples,
                      "confidence": args.confidence, "seed": args.seed, "alpha": args.alpha}
            if args.stats_kind == "ablation":
                variants = {}
                for item in args.variant:
                    name, sep, directory = item.partition("=")
                    if not sep or not name or not directory or name in variants:
                        raise ConfigurationError(f"--variant expects a unique NAME=DIR, got {item!r}")
                    variants[name] = directory
                for written in ablation_statistics(args.full_dir, variants, datasets=args.datasets,
                                                   output_dir=args.output_dir, **common).values():
                    print(written)
            elif args.stats_kind == "fewshot":
                for written in fewshot_statistics(args.results_dir, datasets=args.datasets,
                                                  output_dir=args.output_dir, **common).values():
                    print(written)
            else:
                print(prompt_statistics(args.results, output=args.output, **common))
            return 0
        else:
            summary_path, figure_path = create_report_artifacts(args.results, args.output_dir)
            print(summary_path)
            print(figure_path)
            return 0
    except (ConfigurationError, RuntimeError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"clip-eval: error: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
