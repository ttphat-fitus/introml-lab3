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
