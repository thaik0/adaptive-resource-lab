"""Command-line interface for config-driven canonical experiment runs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .config import ConfigurationError, load_experiment_config
from .runner import run_configured_experiment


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process status code for callers and tests."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command != "run":
        parser.error(f"unsupported command {arguments.command!r}")

    try:
        config = load_experiment_config(arguments.config)
    except ConfigurationError as error:
        parser.error(str(error))

    result = run_configured_experiment(config)
    print(
        f"Completed {config.experiment}: {len(result.trials)} trial(s), "
        f"{len(result.summaries)} policy/policies written to {config.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
