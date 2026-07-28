"""Command-line interface for config-driven canonical experiment runs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from .benchmark import BenchmarkConfigurationError, run_benchmark
from .config import ConfigurationError, load_experiment_config
from .runner import TrialExecutionError, run_configured_experiment


def build_parser() -> argparse.ArgumentParser:
    """Build the small standard-library command-line parser."""
    parser = argparse.ArgumentParser(
        prog="arl",
        description="Run a canonical Adaptive Resource Lab experiment from JSON.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="validate and run a JSON experiment configuration"
    )
    run_parser.add_argument("config", type=Path, help="path to a JSON configuration file")
    run_parser.add_argument(
        "--workers",
        type=_positive_worker_count,
        default=1,
        help="number of process workers for independent trials (default: 1)",
    )
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="measure heterogeneous trial execution at fixed scales"
    )
    benchmark_parser.add_argument(
        "--preset",
        default="quick",
        help="fixed benchmark preset to run: quick (default) or full",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process status code for callers and tests."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "benchmark":
        try:
            run_benchmark(arguments.preset)
        except BenchmarkConfigurationError as error:
            parser.error(str(error))
        return 0

    if arguments.command != "run":
        parser.error(f"unsupported command {arguments.command!r}")

    try:
        config = load_experiment_config(arguments.config)
    except ConfigurationError as error:
        parser.error(str(error))

    started_at = perf_counter()
    try:
        result = run_configured_experiment(config, workers=arguments.workers)
    except TrialExecutionError as error:
        parser.error(str(error))
    elapsed_seconds = perf_counter() - started_at
    print(
        f"Completed {len(result.trials)} trials with {arguments.workers} worker(s) "
        f"in {elapsed_seconds:.2f}s. {config.experiment}: "
        f"{len(result.summaries)} policy/policies written to {config.output_dir}"
    )
    return 0


def _positive_worker_count(value: str) -> int:
    """Parse one positive process-worker count for the CLI."""
    try:
        workers = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be an integer") from error
    if workers < 1:
        raise argparse.ArgumentTypeError("workers must be at least 1")
    return workers


if __name__ == "__main__":
    raise SystemExit(main())
