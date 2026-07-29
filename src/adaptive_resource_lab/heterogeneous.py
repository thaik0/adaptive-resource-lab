"""Reproducible heterogeneous-workload experiment.

This scenario is intentionally narrow: three observable request classes and
three servers with distinct hidden service-time profiles. Existing policies
retain their global service-time estimate per server; Contextual Queue-Aware
UCB adds the deliberately small comparison that learns one estimate per
``(server_id, workload_class)`` pair.
"""

from __future__ import annotations

import csv
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import mean, stdev

from .baseline import (
    ARRIVAL_INTERVAL,
    build_policy,
)
from .metrics import MetricsCollector
from .models import (
    Request,
    RequestOutcome,
    ServerConfig,
    WorkloadClass,
    WorkloadServiceProfile,
)
from .policies import ContextualQueueAwareUCBPolicy, RoutingPolicy
from .policy_registry import HETEROGENEOUS_POLICY_IDENTIFIERS, policy_definition
from .simulator import Simulator

DEFAULT_OUTPUT_DIR = Path("results/heterogeneous")
DEFAULT_REQUEST_COUNT = 600
DEFAULT_TRIAL_SEEDS = tuple(range(20))
DEFAULT_WORKLOAD_SEED = 2026
SERVER_IDS = (0, 1, 2)
WORKLOAD_CLASSES = (
    WorkloadClass.SMALL,
    WorkloadClass.MEDIUM,
    WorkloadClass.LARGE,
)
CONTEXTUAL_QUEUE_AWARE_UCB_NAME = policy_definition(
    "contextual_queue_aware_ucb"
).display_name
HETEROGENEOUS_POLICY_NAMES = tuple(
    policy_definition(identifier).display_name
    for identifier in HETEROGENEOUS_POLICY_IDENTIFIERS
)


def build_heterogeneous_policy(
    policy_name: str, *, contextual_backend: str = "python"
) -> RoutingPolicy:
    """Build one existing policy or the contextual policy for this scenario.

    Canonical callers leave ``contextual_backend`` at ``"python"``. The
    internal override exists solely for controlled parity and performance
    measurement of the optional native scoring kernel.
    """
    if policy_name == CONTEXTUAL_QUEUE_AWARE_UCB_NAME:
        return ContextualQueueAwareUCBPolicy(alpha=1.0, backend=contextual_backend)
    return build_policy(policy_name)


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
    "small_mean_latency",
    "small_p95_latency",
    "small_mean_queue_delay",
    "medium_mean_latency",
    "medium_p95_latency",
    "medium_mean_queue_delay",
    "large_mean_latency",
    "large_p95_latency",
    "large_mean_queue_delay",
    "small_server_0_requests",
    "small_server_1_requests",
    "small_server_2_requests",
    "medium_server_0_requests",
    "medium_server_1_requests",
    "medium_server_2_requests",
    "large_server_0_requests",
    "large_server_1_requests",
    "large_server_2_requests",
)
NUMERIC_TRIAL_FIELDS = TRIAL_FIELDNAMES[3:]


@dataclass(frozen=True)
class TrialResult:
    """One policy's overall, class-specific, and routing metrics for one seed."""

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
    small_mean_latency: float
    small_p95_latency: float
    small_mean_queue_delay: float
    medium_mean_latency: float
    medium_p95_latency: float
    medium_mean_queue_delay: float
    large_mean_latency: float
    large_p95_latency: float
    large_mean_queue_delay: float
    small_server_0_requests: int
    small_server_1_requests: int
    small_server_2_requests: int
    medium_server_0_requests: int
    medium_server_1_requests: int
    medium_server_2_requests: int
    large_server_0_requests: int
    large_server_1_requests: int
    large_server_2_requests: int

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
    """All aggregate metrics for one policy over its heterogeneous trials."""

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
    """The trial and summary data written by a heterogeneous run."""

    trials: tuple[TrialResult, ...]
    summaries: tuple[PolicySummary, ...]


@dataclass(frozen=True)
class StressTrialResult:
    """Minimal deterministic result returned by one stress-only trial.

    Stress measurements intentionally avoid the canonical experiment's metric
    aggregation and CSV schema.  The ordered IDs and routing counts are enough
    for the benchmark to validate the larger pool without turning timing data
    into a new scientific experiment output.
    """

    seed: int
    request_count: int
    server_ids: tuple[int, ...]
    server_request_counts: tuple[int, ...]


@dataclass(frozen=True)
class _WorkloadMetrics:
    """Internal metrics derived from outcomes for one known workload class."""

    mean_latency: float
    p95_latency: float
    mean_queue_delay: float
    server_request_counts: dict[int, int]


def build_server_configs() -> list[ServerConfig]:
    """Build the three hidden specialist servers for this experiment.

    ``mean_service_time`` remains present for compatibility with the public
    configuration model, but each profile controls actual sampling here.
    """
    return [
        ServerConfig(
            server_id=0,
            mean_service_time=1.0,
            cost_per_request=0.05,
            failure_probability=0.01,
            capacity=1,
            workload_service_profile=WorkloadServiceProfile(
                small=0.45,
                medium=1.00,
                large=2.20,
            ),
        ),
        ServerConfig(
            server_id=1,
            mean_service_time=1.0,
            cost_per_request=0.025,
            failure_probability=0.02,
            capacity=1,
            workload_service_profile=WorkloadServiceProfile(
                small=0.90,
                medium=0.65,
                large=1.10,
            ),
        ),
        ServerConfig(
            server_id=2,
            mean_service_time=1.0,
            cost_per_request=0.01,
            failure_probability=0.03,
            capacity=1,
            workload_service_profile=WorkloadServiceProfile(
                small=1.60,
                medium=1.00,
                large=0.55,
            ),
        ),
    ]


def build_stress_server_configs(server_count: int) -> list[ServerConfig]:
    """Build a deterministic larger pool by cycling canonical specialists.

    This builder is deliberately separate from :func:`build_server_configs`:
    canonical heterogeneous runs retain their explicit three-server definition
    and associated deterministic outputs.  Larger pools repeat the existing
    SMALL, MEDIUM, and LARGE specialization patterns in server-ID order.
    """
    if isinstance(server_count, bool) or not isinstance(server_count, int):
        raise TypeError("server_count must be an integer")
    if server_count < 1:
        raise ValueError("server_count must be positive")

    specialist_templates = build_server_configs()
    return [
        ServerConfig(
            server_id=server_id,
            mean_service_time=template.mean_service_time,
            cost_per_request=template.cost_per_request,
            failure_probability=template.failure_probability,
            capacity=template.capacity,
            workload_service_profile=template.workload_service_profile,
        )
        for server_id in range(server_count)
        for template in (specialist_templates[server_id % len(specialist_templates)],)
    ]


def build_requests(
    request_count: int = DEFAULT_REQUEST_COUNT,
    *,
    workload_seed: int = DEFAULT_WORKLOAD_SEED,
) -> list[Request]:
    """Build an exactly balanced, deterministically shuffled workload.

    The workload RNG is deliberately separate from simulation seeds so every
    policy and trial receives the same order without aligning classes with the
    three-server Round Robin cycle.
    """
    if request_count < len(WORKLOAD_CLASSES):
        raise ValueError("request_count must allow at least one request per class")
    if request_count % len(WORKLOAD_CLASSES) != 0:
        raise ValueError("request_count must be divisible by three")

    requests_per_class = request_count // len(WORKLOAD_CLASSES)
    classes = [
        workload_class
        for workload_class in WORKLOAD_CLASSES
        for _ in range(requests_per_class)
    ]
    random.Random(workload_seed).shuffle(classes)
    return [
        Request(
            request_id=request_id,
            arrival_time=request_id * ARRIVAL_INTERVAL,
            size=1.0,
            priority=0,
            sla=None,
            workload_class=workload_class,
        )
        for request_id, workload_class in enumerate(classes)
    ]


def run_trial(
    policy_name: str,
    seed: int,
    *,
    trial: int = 0,
    requests: Sequence[Request] | None = None,
    request_count: int = DEFAULT_REQUEST_COUNT,
    workload_seed: int = DEFAULT_WORKLOAD_SEED,
    contextual_backend: str = "python",
) -> TrialResult:
    """Run one independently seeded policy trial against a fixed workload.

    Supplying requests retains the existing direct-workload behavior.  When
    requests are omitted, the optional count and workload seed construct the
    same canonical workload by default and permit internal benchmark scaling.
    """
    workload = (
        build_requests(request_count, workload_seed=workload_seed)
        if requests is None
        else list(requests)
    )
    requests_by_id = {request.request_id: request for request in workload}
    if len(requests_by_id) != len(workload):
        raise ValueError("heterogeneous requests must have unique request IDs")

    collector = MetricsCollector()
    outcomes = Simulator(
        build_server_configs(),
        policy=build_heterogeneous_policy(
            policy_name, contextual_backend=contextual_backend
        ),
        seed=seed,
    ).run(workload, metrics_collector=collector)
    overall = collector.summary()
    class_metrics = _summarize_workload_classes(outcomes, requests_by_id)

    return TrialResult(
        policy=policy_name,
        trial=trial,
        seed=seed,
        total_requests=overall.total_requests,
        successful_requests=overall.successful_requests,
        failed_requests=overall.failed_requests,
        mean_total_latency=overall.mean_total_latency,
        p95_total_latency=overall.p95_total_latency,
        mean_queue_delay=overall.mean_queue_delay,
        mean_service_time=overall.mean_service_time,
        failure_rate=overall.failure_rate,
        total_cost=overall.total_cost,
        mean_cost_per_request=overall.mean_cost_per_request,
        server_0_requests=overall.server_request_counts.get(0, 0),
        server_1_requests=overall.server_request_counts.get(1, 0),
        server_2_requests=overall.server_request_counts.get(2, 0),
        small_mean_latency=class_metrics[WorkloadClass.SMALL].mean_latency,
        small_p95_latency=class_metrics[WorkloadClass.SMALL].p95_latency,
        small_mean_queue_delay=class_metrics[WorkloadClass.SMALL].mean_queue_delay,
        medium_mean_latency=class_metrics[WorkloadClass.MEDIUM].mean_latency,
        medium_p95_latency=class_metrics[WorkloadClass.MEDIUM].p95_latency,
        medium_mean_queue_delay=class_metrics[WorkloadClass.MEDIUM].mean_queue_delay,
        large_mean_latency=class_metrics[WorkloadClass.LARGE].mean_latency,
        large_p95_latency=class_metrics[WorkloadClass.LARGE].p95_latency,
        large_mean_queue_delay=class_metrics[WorkloadClass.LARGE].mean_queue_delay,
        small_server_0_requests=(
            class_metrics[WorkloadClass.SMALL].server_request_counts.get(0, 0)
        ),
        small_server_1_requests=(
            class_metrics[WorkloadClass.SMALL].server_request_counts.get(1, 0)
        ),
        small_server_2_requests=(
            class_metrics[WorkloadClass.SMALL].server_request_counts.get(2, 0)
        ),
        medium_server_0_requests=(
            class_metrics[WorkloadClass.MEDIUM].server_request_counts.get(0, 0)
        ),
        medium_server_1_requests=(
            class_metrics[WorkloadClass.MEDIUM].server_request_counts.get(1, 0)
        ),
        medium_server_2_requests=(
            class_metrics[WorkloadClass.MEDIUM].server_request_counts.get(2, 0)
        ),
        large_server_0_requests=(
            class_metrics[WorkloadClass.LARGE].server_request_counts.get(0, 0)
        ),
        large_server_1_requests=(
            class_metrics[WorkloadClass.LARGE].server_request_counts.get(1, 0)
        ),
        large_server_2_requests=(
            class_metrics[WorkloadClass.LARGE].server_request_counts.get(2, 0)
        ),
    )


def run_stress_trial(
    policy_name: str,
    seed: int,
    *,
    request_count: int,
    server_count: int,
    workload_seed: int = DEFAULT_WORKLOAD_SEED,
    contextual_backend: str = "python",
) -> StressTrialResult:
    """Run one larger-pool simulation and retain only routing validation data.

    The workload is exactly the canonical scalable heterogeneous workload;
    server count is the sole environmental variable.  This is intentionally
    not a canonical experiment path and does not write experiment artifacts.
    """
    server_configs = build_stress_server_configs(server_count)
    workload = build_requests(request_count, workload_seed=workload_seed)
    outcomes = Simulator(
        server_configs,
        policy=build_heterogeneous_policy(
            policy_name, contextual_backend=contextual_backend
        ),
        seed=seed,
    ).run(workload)
    server_ids = tuple(config.server_id for config in server_configs)
    routing_counts_by_id = {server_id: 0 for server_id in server_ids}
    for outcome in outcomes:
        try:
            routing_counts_by_id[outcome.server_id] += 1
        except KeyError as error:
            raise RuntimeError(
                f"stress trial routed to unknown server ID {outcome.server_id}"
            ) from error

    return StressTrialResult(
        seed=seed,
        request_count=request_count,
        server_ids=server_ids,
        server_request_counts=tuple(
            routing_counts_by_id[server_id] for server_id in server_ids
        ),
    )


def run_trials(
    *,
    policy_names: Sequence[str] = HETEROGENEOUS_POLICY_NAMES,
    seeds: Sequence[int] = DEFAULT_TRIAL_SEEDS,
    requests: Sequence[Request] | None = None,
    contextual_backend: str = "python",
) -> list[TrialResult]:
    """Run each canonical policy against identical arrivals and trial seeds."""
    workload = build_requests() if requests is None else list(requests)
    results: list[TrialResult] = []
    for policy_name in policy_names:
        for trial, seed in enumerate(seeds):
            results.append(
                run_trial(
                    policy_name,
                    seed,
                    trial=trial,
                    requests=workload,
                    contextual_backend=contextual_backend,
                )
            )
    return results


def aggregate_trial_results(
    trial_results: Iterable[TrialResult],
) -> list[PolicySummary]:
    """Aggregate every trial-level metric with sample standard deviations."""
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
    """Write one stable metrics row for every policy and trial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=TRIAL_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for result in trial_results:
            writer.writerow(result.to_row())


def write_summary_metrics_csv(summaries: Iterable[PolicySummary], path: Path) -> None:
    """Write stable per-policy means and sample standard deviations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=SUMMARY_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.to_row())


def format_console_summary(summaries: Sequence[PolicySummary]) -> str:
    """Return compact latency and routing tables for the heterogeneous result."""
    rows = [
        (
            f"{'Policy':<20} {'Overall latency':>15} {'Small latency':>14} "
            f"{'Medium latency':>15} {'Large latency':>14} {'Queue delay':>13}"
        )
    ]
    for summary in summaries:
        metrics = summary.metrics
        rows.append(
            f"{summary.policy:<20} "
            f"{metrics['mean_total_latency'].mean:>15.3f} "
            f"{metrics['small_mean_latency'].mean:>14.3f} "
            f"{metrics['medium_mean_latency'].mean:>15.3f} "
            f"{metrics['large_mean_latency'].mean:>14.3f} "
            f"{metrics['mean_queue_delay'].mean:>13.3f}"
        )

    rows.extend(
        (
            "",
            "Mean routing counts by workload (S0 / S1 / S2):",
            f"{'Policy':<20} {'SMALL':>20} {'MEDIUM':>20} {'LARGE':>20}",
        )
    )
    for summary in summaries:
        metrics = summary.metrics
        counts_by_class = []
        for workload_name in ("small", "medium", "large"):
            counts_by_class.append(
                " / ".join(
                    f"{metrics[f'{workload_name}_server_{server_id}_requests'].mean:.2f}"
                    for server_id in SERVER_IDS
                )
            )
        rows.append(
            f"{summary.policy:<20} "
            f"{counts_by_class[0]:>20} {counts_by_class[1]:>20} "
            f"{counts_by_class[2]:>20}"
        )
    return "\n".join(rows)


def run_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    request_count: int = DEFAULT_REQUEST_COUNT,
    seeds: Sequence[int] = DEFAULT_TRIAL_SEEDS,
    policy_names: Sequence[str] = HETEROGENEOUS_POLICY_NAMES,
    workload_seed: int = DEFAULT_WORKLOAD_SEED,
    print_summary: bool = True,
) -> ExperimentResult:
    """Run the canonical heterogeneous experiment and write its artifacts."""
    workload = build_requests(request_count, workload_seed=workload_seed)
    trials = run_trials(policy_names=policy_names, seeds=seeds, requests=workload)
    summaries = aggregate_trial_results(trials)

    output_dir = Path(output_dir)
    write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
    write_summary_metrics_csv(summaries, output_dir / "summary_metrics.csv")

    from .plotting import create_heterogeneous_plots

    create_heterogeneous_plots(summaries, output_dir)
    if print_summary:
        print(format_console_summary(summaries))
    return ExperimentResult(trials=tuple(trials), summaries=tuple(summaries))


def _summarize_workload_classes(
    outcomes: Sequence[RequestOutcome],
    requests_by_id: dict[int, Request],
) -> dict[WorkloadClass, _WorkloadMetrics]:
    """Associate outcomes with original requests and summarize each class."""
    outcomes_by_class: dict[WorkloadClass, list[RequestOutcome]] = {
        workload_class: [] for workload_class in WORKLOAD_CLASSES
    }
    for outcome in outcomes:
        try:
            request = requests_by_id[outcome.request_id]
        except KeyError as error:
            raise ValueError(
                f"outcome references unknown request ID {outcome.request_id}"
            ) from error
        outcomes_by_class[request.workload_class].append(outcome)

    return {
        workload_class: _summarize_one_workload(outcomes_by_class[workload_class])
        for workload_class in WORKLOAD_CLASSES
    }


def _summarize_one_workload(
    outcomes: Sequence[RequestOutcome],
) -> _WorkloadMetrics:
    """Calculate latency, nearest-rank p95, and routing counts for one class."""
    if not outcomes:
        raise ValueError("each workload class requires at least one outcome")

    latencies = sorted(outcome.total_latency for outcome in outcomes)
    request_count = len(outcomes)
    server_request_counts: dict[int, int] = {}
    for outcome in outcomes:
        server_request_counts[outcome.server_id] = (
            server_request_counts.get(outcome.server_id, 0) + 1
        )
    return _WorkloadMetrics(
        mean_latency=sum(latencies) / request_count,
        p95_latency=latencies[ceil(0.95 * request_count) - 1],
        mean_queue_delay=(
            sum(outcome.queue_delay for outcome in outcomes) / request_count
        ),
        server_request_counts=server_request_counts,
    )


def main() -> None:
    """Run the canonical heterogeneous experiment from the command line."""
    run_experiment()


if __name__ == "__main__":
    main()
