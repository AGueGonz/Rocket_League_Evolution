"""CLI tool: compare multiple structured experiment JSON logs side by side.

Loads any number of JSON log files written by src.logger.ExperimentLogger
and prints a comparison table showing key metrics and config differences.

Usage::

    python -m experiments.compare_runs path/to/run1.json path/to/run2.json ...

Options:
    --glob PATTERN   Glob pattern to find log files (alternative to listing paths).

Examples::

    # Compare two specific runs
    python -m experiments.compare_runs experiments/runs/baseline_run_*.json

    # Compare all logs in the runs directory
    python -m experiments.compare_runs --glob "experiments/runs/*.json"
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from src.logger import compare_logs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare multiple structured experiment JSON logs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Paths to experiment JSON log files",
    )
    parser.add_argument(
        "--glob",
        dest="glob_pattern",
        default=None,
        help="Glob pattern to find log files (e.g. 'experiments/runs/*.json')",
    )
    args = parser.parse_args()

    paths: list[Path] = [Path(p) for p in args.paths]

    if args.glob_pattern:
        matched = sorted(glob.glob(args.glob_pattern))
        if not matched:
            print(f"No files matched pattern: {args.glob_pattern}")
        paths.extend(Path(p) for p in matched)

    # Deduplicate while preserving order
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)

    if not unique_paths:
        parser.error(
            "No log files specified. Provide file paths or use --glob PATTERN."
        )

    print(f"Comparing {len(unique_paths)} experiment log(s):")
    for p in unique_paths:
        print(f"  {p}")

    compare_logs(unique_paths)


if __name__ == "__main__":
    main()
