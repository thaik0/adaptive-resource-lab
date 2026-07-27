"""Reproducible baseline experiment for the routing simulator.

This module intentionally keeps one fixed scenario rather than providing a
general experiment framework. Arrivals are deterministic so the first
comparison isolates the routing policies while service times and failures
remain stochastic within the simulator.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from .metrics import MetricsCollector
from .models import Request, ServerConfig
from .policies import (
    EpsilonGreedyPolicy,
    LeastLoadedPolicy,
    QueueAwareUCBPolicy,
    RandomPolicy,
    RoundRobinPolicy,
    RoutingPolicy,
    SlidingWindowUCBPolicy,
    UCBPolicy,
)
from .simulator import Simulator

DEFAULT_OUTPUT_DIR = Path("results/baseline")
DEFAULT_REQUEST_COUNT = 500
DEFAULT_TRIAL_SEEDS = tuple(range(20))
ARRIVAL_INTERVAL = 0.4
SERVER_IDS = (0, 1, 2)

PolicyFactory = Callable[[], RoutingPolicy]

POLICY_FACTORIES: dict[str, PolicyFactory] = {
    "Random": RandomPolicy,
    "Round Robin": RoundRobinPolicy,
    "Least Loaded": LeastLoadedPolicy,
    "Epsilon Greedy": lambda: EpsilonGreedyPolicy(epsilon=0.1),
    "UCB": lambda: UCBPolicy(alpha=1.0),
    "Queue-Aware UCB": lambda: QueueAwareUCBPolicy(alpha=1.0),
    "Sliding-Window UCB": lambda: SlidingWindowUCBPolicy(
        alpha=1.0, window_size=50
    ),
}
POLICY_NAMES = tuple(POLICY_FACTORIES)

TRIAL_FIELDNAMES = (
    "policy",
    "trial",
    "seed",
    "total_requests",
    "successful_requests",
    "failed_requests",
    "mean_total_latency",
    "p95_total_latency",
    "mean_queue_delay",
    "mean_service_time",
    "failure_rate",
    "total_cost",
    "mean_cost_per_request",
    "server_0_requests",
    "server_1_requests",
    "server_2_requests",
)

NUMERIC_TRIAL_FIELDS = TRIAL_FIELDNAMES[3:]


@dataclass(frozen=True)
class TrialResult:
    """One policy's metrics from one independently seeded trial."""

    policy: str
    trial: int
    seed: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    mean_total_latency: float
    p95_total_latency: float
    mean_queue_delay: float
    mean_service_time: float
    failure_rate: float
    total_cost: float
    mean_cost_per_request: float
    server_0_requests: int
    server_1_requests: int
    server_2_requests: int

    def to_row(self) -> dict[str, str | int | float]:
        """Return the stable CSV representation of this trial."""
        return {field: getattr(self, field) for field in TRIAL_FIELDNAMES}


@dataclass(frozen=True)
class MetricAggregate:
    """Mean and sample standard deviation for one metric over trials."""

    mean: float
    std: float


@dataclass(frozen=True)
class PolicySummary:
    """All aggregated trial metrics for one human-readable policy name."""

    policy: str
    metrics: dict[str, MetricAggregate]

    def to_row(self) -> dict[str, str | float]:
        """Return a flat CSV row with descriptive aggregate column names."""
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
    """The trial and summary data written by a baseline experiment run."""

    trials: tuple[TrialResult, ...]
    summaries: tuple[PolicySummary, ...]


def build_policy(policy_name: str) -> RoutingPolicy:
    """Build a fresh canonical policy selected by its display name.

    Each trial receives a new policy instance so learned state cannot leak
    between policy/trial combinations. The regime-change experiment reuses
    this same canonical policy set.
    """
    try:
        return POLICY_FACTORIES[policy_name]()
    except KeyError as error:
        valid_names = ", ".join(POLICY_NAMES)
        raise ValueError(
            f"unknown policy {policy_name!r}; expected one of {valid_names}"
        ) from error


def build_server_configs() -> list[ServerConfig]:
    """Build fresh configurations for the fixed three-server baseline scenario."""
    return [
        ServerConfig(
            server_id=0,
            mean_service_time=0.8,
            cost_per_request=0.05,
            failure_probability=0.01,
            capacity=1,
        ),
        ServerConfig(
            server_id=1,
            mean_service_time=1.2,
            cost_per_request=0.025,
            failure_probability=0.02,
            capacity=1,
        ),
        ServerConfig(
            server_id=2,
            mean_service_time=1.8,
            cost_per_request=0.01,
            failure_probability=0.03,
            capacity=1,
        ),
    ]


def build_requests(request_count: int = DEFAULT_REQUEST_COUNT) -> list[Request]:
    """Build the deterministic arrival workload used by the baseline experiment."""
    if request_count < 1:
        raise ValueError("request_count must be at least one")

    return [
        Request(
            request_id=index,
            arrival_time=index * ARRIVAL_INTERVAL,
            size=1.0,
            priority=0,
            sla=None,
        )
        for index in range(request_count)
    ]


def run_trial(
    policy_name: str,
    seed: int,
    *,
    trial: int = 0,
    requests: Sequence[Request] | None = None,
) -> TrialResult:
    """Run one independently seeded trial of the stationary scenario."""
    policy = build_policy(policy_name)

    workload = build_requests() if requests is None else list(requests)
    simulator = Simulator(build_server_configs(), policy=policy, seed=seed)
    collector = MetricsCollector()
    simulator.run(workload, metrics_collector=collector)
    metrics = collector.summary()

    return TrialResult(
        policy=policy_name,
        trial=trial,
        seed=seed,
        total_requests=metrics.total_requests,
        successful_requests=metrics.successful_requests,
        failed_requests=metrics.failed_requests,
        mean_total_latency=metrics.mean_total_latency,
        p95_total_latency=metrics.p95_total_latency,
        mean_queue_delay=metrics.mean_queue_delay,
        mean_service_time=metrics.mean_service_time,
        failure_rate=metrics.failure_rate,
        total_cost=metrics.total_cost,
        mean_cost_per_request=metrics.mean_cost_per_request,
        server_0_requests=metrics.server_request_counts.get(0, 0),
        server_1_requests=metrics.server_request_counts.get(1, 0),
        server_2_requests=metrics.server_request_counts.get(2, 0),
    )


def run_trials(
    *,
    policy_names: Sequence[str] = POLICY_NAMES,
    seeds: Sequence[int] = DEFAULT_TRIAL_SEEDS,
    requests: Sequence[Request] | None = None,
) -> list[TrialResult]:
    """Run every policy against the same workload and independently seeded trials."""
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
    """Aggregate each policy separately using sample standard deviations.

    A single trial has no sample variance, so its standard deviation is
    reported as ``0.0``. Trial-level p95 values are averaged; request-level
    latencies are deliberately not pooled across trials.
    """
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
    """Write stable, one-row-per-trial metrics to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=TRIAL_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for result in trial_results:
            writer.writerow(result.to_row())


def write_summary_metrics_csv(summaries: Iterable[PolicySummary], path: Path) -> None:
    """Write stable, one-row-per-policy aggregate metrics to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=SUMMARY_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.to_row())


def format_console_summary(summaries: Sequence[PolicySummary]) -> str:
    """Return a compact, dependency-free table of primary aggregate metrics."""
    header = (
        f"{'Policy':<15} {'Mean latency':>13} {'p95 latency':>13} "
        f"{'Queue delay':>13} {'Failure rate':>13} {'Mean cost':>13}"
    )
    rows = [header]
    for summary in summaries:
        metrics = summary.metrics
        rows.append(
            f"{summary.policy:<15} "
            f"{metrics['mean_total_latency'].mean:>13.3f} "
            f"{metrics['p95_total_latency'].mean:>13.3f} "
            f"{metrics['mean_queue_delay'].mean:>13.3f} "
            f"{metrics['failure_rate'].mean:>12.2%} "
            f"{metrics['mean_cost_per_request'].mean:>13.4f}"
        )
    return "\n".join(rows)


def run_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    request_count: int = DEFAULT_REQUEST_COUNT,
    seeds: Sequence[int] = DEFAULT_TRIAL_SEEDS,
    policy_names: Sequence[str] = POLICY_NAMES,
) -> ExperimentResult:
    """Run the fixed baseline, write its CSVs and plots, and print its summary."""
    workload = build_requests(request_count)
    trials = run_trials(policy_names=policy_names, seeds=seeds, requests=workload)
    summaries = aggregate_trial_results(trials)

    output_dir = Path(output_dir)
    write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
    write_summary_metrics_csv(summaries, output_dir / "summary_metrics.csv")

    from .plotting import create_baseline_plots

    create_baseline_plots(summaries, output_dir)
    print(format_console_summary(summaries))
    return ExperimentResult(trials=tuple(trials), summaries=tuple(summaries))


def main() -> None:
    """Run the canonical baseline experiment from a command-line entry point."""
    run_experiment()


if __name__ == "__main__":
    main()
