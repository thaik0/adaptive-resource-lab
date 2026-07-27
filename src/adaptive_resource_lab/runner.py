"""Dispatch validated configurations to existing canonical experiments."""

from __future__ import annotations

from collections.abc import Callable

from . import baseline, heterogeneous, regime_change
from .config import ExperimentRunConfig
from .policy_registry import policy_display_name

ExperimentResult = (
    baseline.ExperimentResult
    | regime_change.ExperimentResult
    | heterogeneous.ExperimentResult
)
ExperimentRunner = Callable[[ExperimentRunConfig], ExperimentResult]


def run_configured_experiment(config: ExperimentRunConfig) -> ExperimentResult:
    """Run one canonical experiment using selected policies and exact seeds."""
    try:
        runner = _EXPERIMENT_RUNNERS[config.experiment]
    except KeyError as error:
        raise ValueError(f"unsupported experiment {config.experiment!r}") from error
    return runner(config)


def _policy_names(config: ExperimentRunConfig) -> tuple[str, ...]:
    """Translate config identifiers without changing their requested order."""
    return tuple(policy_display_name(identifier) for identifier in config.policies)


def _run_baseline(config: ExperimentRunConfig) -> baseline.ExperimentResult:
    return baseline.run_experiment(
        config.output_dir,
        seeds=config.seeds,
        policy_names=_policy_names(config),
        print_summary=False,
    )


def _run_regime_change(config: ExperimentRunConfig) -> regime_change.ExperimentResult:
    return regime_change.run_experiment(
        config.output_dir,
        seeds=config.seeds,
        policy_names=_policy_names(config),
        print_summary=False,
    )


def _run_heterogeneous(config: ExperimentRunConfig) -> heterogeneous.ExperimentResult:
    return heterogeneous.run_experiment(
        config.output_dir,
        seeds=config.seeds,
        policy_names=_policy_names(config),
        print_summary=False,
    )


_EXPERIMENT_RUNNERS: dict[str, ExperimentRunner] = {
    "baseline": _run_baseline,
    "regime_change": _run_regime_change,
    "heterogeneous": _run_heterogeneous,
}
