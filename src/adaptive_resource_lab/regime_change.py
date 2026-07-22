"""Reproducible nonstationary service-time experiment.

This module keeps the changing environment separate from the stationary
baseline. Policies receive only their usual completed request outcomes; they
are never told that a service-time regime has changed.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import mean, stdev

from .baseline import (
    DEFAULT_REQUEST_COUNT,
    DEFAULT_TRIAL_SEEDS,
    POLICY_FACTORIES,
    POLICY_NAMES,
    build_requests,
    build_server_configs,
)
from .metrics import MetricsCollector
from .models import Request, RequestOutcome, ServiceTimeChange
from .simulator import Simulator

DEFAULT_OUTPUT_DIR = Path("results/regime_change")
REGIME_CHANGE_TIME = 100.0
SERVER_IDS = (0, 1, 2)

TRIAL_FIELDNAMES = (
    "policy",
    "trial",
    "seed",
    "overall_mean_latency",
    "overall_p95_latency",
    "overall_mean_queue_delay",
    "overall_failure_rate",
    "overall_mean_cost",
    "pre_change_mean_latency",
    "pre_change_p95_latency",
    "pre_change_mean_queue_delay",
    "pre_change_failure_rate",
    "post_change_mean_latency",
    "post_change_p95_latency",
    "post_change_mean_queue_delay",
    "post_change_failure_rate",
    "pre_server_0_requests",
    "pre_server_1_requests",
    "pre_server_2_requests",
    "post_server_0_requests",
    "post_server_1_requests",
    "post_server_2_requests",
)
NUMERIC_TRIAL_FIELDS = TRIAL_FIELDNAMES[3:]


@dataclass(frozen=True)
class TrialResult:
    """One policy's overall and phase-specific result from one trial."""

    policy: str
    trial: int
    seed: int
    overall_mean_latency: float
    overall_p95_latency: float
    overall_mean_queue_delay: float
    overall_failure_rate: float
    overall_mean_cost: float
    pre_change_mean_latency: float
    pre_change_p95_latency: float
    pre_change_mean_queue_delay: float
    pre_change_failure_rate: float
    post_change_mean_latency: float
    post_change_p95_latency: float
    post_change_mean_queue_delay: float
    post_change_failure_rate: float
    pre_server_0_requests: int
    pre_server_1_requests: int
    pre_server_2_requests: int
    post_server_0_requests: int
    post_server_1_requests: int
    post_server_2_requests: int

    def to_row(self) -> dict[str, str | int | float]:
        """Return the stable CSV representation of this trial."""
        return {field: getattr(self, field) for field in TRIAL_FIELDNAMES}


@dataclass(frozen=True)
class MetricAggregate:
    """Mean and sample standard deviation for one trial-level metric."""

    mean: float
    std: float


@dataclass(frozen=True)
class PolicySummary:
    """All aggregate phase metrics for one policy."""

    policy: str
    metrics: dict[str, MetricAggregate]

    def to_row(self) -> dict[str, str | float]:
        """Return a flat, stable CSV row of aggregate metrics."""
        row: dict[str, str | float] = {"policy": self.policy}
        for metric_name in NUMERIC_TRIAL_FIELDS:
            aggregate = self.metrics[metric_name]
            row[f"{metric_name}_mean"] = aggregate.mean
            row[f"{metric_name}_std"] = aggregate.std
        return row


SUMMARY_FIELDNAMES = (
    "policy",
    *(
        column
        for metric_name in NUMERIC_TRIAL_FIELDS
        for column in (f"{metric_name}_mean", f"{metric_name}_std")
    ),
)


@dataclass(frozen=True)
class ExperimentResult:
    """The trial and summary data created by a regime-change experiment."""

    trials: tuple[TrialResult, ...]
    summaries: tuple[PolicySummary, ...]


@dataclass(frozen=True)
class _PhaseMetrics:
    """Internal aggregate values for one side of the change time."""

    mean_latency: float
    p95_latency: float
    mean_queue_delay: float
    failure_rate: float
    server_request_counts: dict[int, int]


def build_service_time_changes() -> list[ServiceTimeChange]:
    """Build the canonical stable-order service-time change schedule."""
    return [
        ServiceTimeChange(
            time=REGIME_CHANGE_TIME,
            server_id=0,
            new_mean_service_time=1.8,
        ),
        ServiceTimeChange(
            time=REGIME_CHANGE_TIME,
            server_id=1,
            new_mean_service_time=0.7,
        ),
    ]


def run_trial(
    policy_name: str,
    seed: int,
    *,
    trial: int = 0,
    requests: Sequence[Request] | None = None,
) -> TrialResult:
    """Run one fresh canonical nonstationary trial."""
    try:
        policy = POLICY_FACTORIES[policy_name]()
    except KeyError as error:
        valid_names = ", ".join(POLICY_NAMES)
        raise ValueError(f"unknown policy {policy_name!r}; expected one of {valid_names}") from error

    workload = build_requests() if requests is None else list(requests)
    collector = MetricsCollector()
    outcomes = Simulator(
        build_server_configs(),
        policy=policy,
        seed=seed,
        service_time_changes=build_service_time_changes(),
    ).run(workload, metrics_collector=collector)
    overall = collector.summary()
    pre_change, post_change = _split_phase_metrics(outcomes)

    return TrialResult(
        policy=policy_name,
        trial=trial,
        seed=seed,
        overall_mean_latency=overall.mean_total_latency,
        overall_p95_latency=overall.p95_total_latency,
        overall_mean_queue_delay=overall.mean_queue_delay,
        overall_failure_rate=overall.failure_rate,
        overall_mean_cost=overall.mean_cost_per_request,
        pre_change_mean_latency=pre_change.mean_latency,
        pre_change_p95_latency=pre_change.p95_latency,
        pre_change_mean_queue_delay=pre_change.mean_queue_delay,
        pre_change_failure_rate=pre_change.failure_rate,
        post_change_mean_latency=post_change.mean_latency,
        post_change_p95_latency=post_change.p95_latency,
        post_change_mean_queue_delay=post_change.mean_queue_delay,
        post_change_failure_rate=post_change.failure_rate,
        pre_server_0_requests=pre_change.server_request_counts.get(0, 0),
        pre_server_1_requests=pre_change.server_request_counts.get(1, 0),
        pre_server_2_requests=pre_change.server_request_counts.get(2, 0),
        post_server_0_requests=post_change.server_request_counts.get(0, 0),
        post_server_1_requests=post_change.server_request_counts.get(1, 0),
        post_server_2_requests=post_change.server_request_counts.get(2, 0),
    )


def run_trials(
    *,
    policy_names: Sequence[str] = POLICY_NAMES,
    seeds: Sequence[int] = DEFAULT_TRIAL_SEEDS,
    requests: Sequence[Request] | None = None,
) -> list[TrialResult]:
    """Run each policy against identical arrivals with independent seeds."""
    workload = build_requests() if requests is None else list(requests)
    results: list[TrialResult] = []
    for policy_name in policy_names:
        for trial, seed in enumerate(seeds):
            results.append(
                run_trial(policy_name, seed, trial=trial, requests=workload)
            )
    return results


def aggregate_trial_results(
    trial_results: Iterable[TrialResult],
) -> list[PolicySummary]:
    """Aggregate every trial-level metric using sample standard deviations."""
    results_by_policy: dict[str, list[TrialResult]] = {}
    for result in trial_results:
        results_by_policy.setdefault(result.policy, []).append(result)

    summaries: list[PolicySummary] = []
    for policy_name, policy_results in results_by_policy.items():
        metrics: dict[str, MetricAggregate] = {}
        for field_name in NUMERIC_TRIAL_FIELDS:
            values = [float(getattr(result, field_name)) for result in policy_results]
            metrics[field_name] = MetricAggregate(
                mean=mean(values),
                std=stdev(values) if len(values) > 1 else 0.0,
            )
        summaries.append(PolicySummary(policy=policy_name, metrics=metrics))
    return summaries


def write_trial_metrics_csv(trial_results: Iterable[TrialResult], path: Path) -> None:
    """Write one stable metrics record for each policy trial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=TRIAL_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for result in trial_results:
            writer.writerow(result.to_row())


def write_summary_metrics_csv(summaries: Iterable[PolicySummary], path: Path) -> None:
    """Write stable, per-policy means and sample standard deviations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=SUMMARY_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.to_row())


def format_console_summary(summaries: Sequence[PolicySummary]) -> str:
    """Return a compact report that makes post-change routing visible."""
    header = (
        f"{'Policy':<15} {'Overall latency':>15} {'Pre latency':>13} "
        f"{'Post latency':>14} {'Post queue':>13} {'Post S0':>9} {'Post S1':>9}"
    )
    rows = [header]
    for summary in summaries:
        metrics = summary.metrics
        rows.append(
            f"{summary.policy:<15} "
            f"{metrics['overall_mean_latency'].mean:>15.3f} "
            f"{metrics['pre_change_mean_latency'].mean:>13.3f} "
            f"{metrics['post_change_mean_latency'].mean:>14.3f} "
            f"{metrics['post_change_mean_queue_delay'].mean:>13.3f} "
            f"{metrics['post_server_0_requests'].mean:>9.2f} "
            f"{metrics['post_server_1_requests'].mean:>9.2f}"
        )
    return "\n".join(rows)


def run_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    request_count: int = DEFAULT_REQUEST_COUNT,
    seeds: Sequence[int] = DEFAULT_TRIAL_SEEDS,
    policy_names: Sequence[str] = POLICY_NAMES,
) -> ExperimentResult:
    """Run the canonical regime change, write outputs, and print a report."""
    workload = build_requests(request_count)
    trials = run_trials(policy_names=policy_names, seeds=seeds, requests=workload)
    summaries = aggregate_trial_results(trials)

    output_dir = Path(output_dir)
    write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
    write_summary_metrics_csv(summaries, output_dir / "summary_metrics.csv")

    from .plotting import create_regime_change_plots

    create_regime_change_plots(summaries, output_dir)
    print(format_console_summary(summaries))
    return ExperimentResult(trials=tuple(trials), summaries=tuple(summaries))


def _split_phase_metrics(
    outcomes: Sequence[RequestOutcome],
) -> tuple[_PhaseMetrics, _PhaseMetrics]:
    """Classify outcomes using reconstructed arrivals and summarize each phase."""
    pre_change_outcomes: list[RequestOutcome] = []
    post_change_outcomes: list[RequestOutcome] = []
    for outcome in outcomes:
        arrival_time = outcome.start_time - outcome.queue_delay
        if arrival_time < REGIME_CHANGE_TIME:
            pre_change_outcomes.append(outcome)
        else:
            post_change_outcomes.append(outcome)
    return _summarize_phase(pre_change_outcomes), _summarize_phase(post_change_outcomes)


def _summarize_phase(outcomes: Sequence[RequestOutcome]) -> _PhaseMetrics:
    """Calculate one phase's latency, failure, and server-use metrics."""
    if not outcomes:
        raise ValueError("each regime-change trial requires outcomes in both phases")

    request_count = len(outcomes)
    latencies = sorted(outcome.total_latency for outcome in outcomes)
    server_request_counts: dict[int, int] = {}
    for outcome in outcomes:
        server_request_counts[outcome.server_id] = (
            server_request_counts.get(outcome.server_id, 0) + 1
        )

    return _PhaseMetrics(
        mean_latency=sum(latencies) / request_count,
        p95_latency=latencies[ceil(0.95 * request_count) - 1],
        mean_queue_delay=sum(outcome.queue_delay for outcome in outcomes) / request_count,
        failure_rate=(
            sum(not outcome.succeeded for outcome in outcomes) / request_count
        ),
        server_request_counts=server_request_counts,
    )


def main() -> None:
    """Run the canonical nonstationary experiment from the command line."""
    run_experiment()


if __name__ == "__main__":
    main()
