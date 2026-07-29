"""Command-line interface for experiments and local analysis tools."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .benchmark import BenchmarkConfigurationError, run_benchmark
from .comparison import (
    IncompatibleRunsError,
    RunArtifactError,
    compare_runs,
    format_comparison,
    load_run,
)
from .config import ConfigurationError, load_experiment_config
from .profile_run import ProfileConfigurationError, run_profile
from .runner import TrialExecutionError, run_configured_experiment


def build_parser() -> argparse.ArgumentParser:
    """Build the small standard-library command-line parser."""
    parser = argparse.ArgumentParser(
        prog="arl",
        description="Run, compare, benchmark, or profile Adaptive Resource Lab experiments.",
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
    compare_parser = subparsers.add_parser(
        "compare", help="read and compare two completed run directories"
    )
    compare_parser.add_argument("run_a", type=Path, help="first completed run directory")
    compare_parser.add_argument("run_b", type=Path, help="second completed run directory")
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="measure heterogeneous trial execution at fixed scales"
    )
    benchmark_parser.add_argument(
        "--preset",
        default="quick",
        metavar="{quick,full,stress}",
        help="fixed benchmark preset to run: quick (default), full, or stress",
    )
    profile_parser = subparsers.add_parser(
        "profile", help="profile serial heterogeneous trial execution"
    )
    profile_parser.add_argument(
        "--requests",
        type=_positive_profile_value,
        default=60_000,
        help="balanced requests per trial (default: 60000)",
    )
    profile_parser.add_argument(
        "--trials",
        type=_positive_profile_value,
        default=20,
        help="serial trials to profile (default: 20)",
    )
    profile_parser.add_argument(
        "--servers",
        type=_positive_profile_value,
        default=3,
        help="deterministic heterogeneous servers per trial (default: 3)",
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

    if arguments.command == "profile":
        try:
            run_profile(
                request_count=arguments.requests,
                trial_count=arguments.trials,
                server_count=arguments.servers,
            )
        except ProfileConfigurationError as error:
            parser.error(str(error))
        return 0

    if arguments.command == "compare":
        try:
            comparison = compare_runs(load_run(arguments.run_a), load_run(arguments.run_b))
        except (RunArtifactError, IncompatibleRunsError) as error:
            parser.error(str(error))
        print(format_comparison(comparison))
        return 0

    if arguments.command != "run":
        parser.error(f"unsupported command {arguments.command!r}")

    try:
        config = load_experiment_config(arguments.config)
    except ConfigurationError as error:
        parser.error(str(error))

    try:
        result = run_configured_experiment(config, workers=arguments.workers)
    except TrialExecutionError as error:
        parser.error(str(error))
    print(
        f"Completed {result.trial_count} trials with {arguments.workers} worker(s) "
        f"in {result.elapsed_seconds:.2f}s.\nRun: {result.run_dir}"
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


def _positive_profile_value(value: str) -> int:
    """Parse one positive profiling workload size or trial count."""
    try:
        parsed_value = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be an integer") from error
    if parsed_value < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed_value


if __name__ == "__main__":
    raise SystemExit(main())
