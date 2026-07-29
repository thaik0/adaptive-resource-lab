"""Small, reproducible performance measurements for trial execution.

The benchmark deliberately shares the runner's task execution path while
omitting experiment aggregation, artifact writing, and plotting.  Its wall
clock values are observations of the current machine, not deterministic
simulation artifacts.
"""

from __future__ import annotations

import csv
import os
import platform
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from .heterogeneous import (
    CONTEXTUAL_QUEUE_AWARE_UCB_NAME,
    DEFAULT_WORKLOAD_SEED,
    StressTrialResult,
    WORKLOAD_CLASSES,
)
from .runner import TrialResult, TrialTask, execute_trial_tasks, validate_worker_count

BENCHMARK_POLICY_ID = "contextual_queue_aware_ucb"
BENCHMARK_POLICY_NAME = CONTEXTUAL_QUEUE_AWARE_UCB_NAME
BENCHMARK_RESULTS_PATH = Path("benchmarks/results/benchmark_results.csv")
STRESS_BENCHMARK_RESULTS_PATH = Path("benchmarks/results/stress_results.csv")


class BenchmarkConfigurationError(ValueError):
    """Raised when a benchmark preset does not describe a valid measurement."""


@dataclass(frozen=True)
class BenchmarkPreset:
    """A fixed set of workload scales and worker counts for one benchmark."""

    name: str
    request_counts: tuple[int, ...]
    trial_count: int
    worker_counts: tuple[int, ...]
    repetitions: int
    server_counts: tuple[int, ...] = (3,)


BENCHMARK_PRESETS: dict[str, BenchmarkPreset] = {
    "quick": BenchmarkPreset(
        name="quick",
        request_counts=(600, 6_000),
        trial_count=8,
        worker_counts=(1, 2, 4),
        repetitions=1,
    ),
    "full": BenchmarkPreset(
        name="full",
        request_counts=(600, 6_000, 60_000),
        trial_count=20,
        worker_counts=(1, 2, 4),
        repetitions=3,
    ),
    "stress": BenchmarkPreset(
        name="stress",
        request_counts=(6_000, 60_000),
        trial_count=10,
        worker_counts=(1,),
        repetitions=3,
        server_counts=(3, 10, 30, 100),
    ),
}


@dataclass(frozen=True)
class BenchmarkResult:
    """One machine-dependent timing summary for a workload and worker count."""

    request_count: int
    trial_count: int
    worker_count: int
    repetitions: int
    mean_elapsed_seconds: float
    min_elapsed_seconds: float
    total_requests_simulated: int
    trials_per_second: float
    requests_per_second: float
    speedup: float
    parallel_efficiency: float

    def to_row(self) -> dict[str, int | float]:
        """Return a flat row suitable for the benchmark CSV."""
        return {
            "request_count": self.request_count,
            "trial_count": self.trial_count,
            "worker_count": self.worker_count,
            "repetitions": self.repetitions,
            "mean_elapsed_seconds": self.mean_elapsed_seconds,
            "min_elapsed_seconds": self.min_elapsed_seconds,
            "total_requests_simulated": self.total_requests_simulated,
            "trials_per_second": self.trials_per_second,
            "requests_per_second": self.requests_per_second,
            "speedup": self.speedup,
            "parallel_efficiency": self.parallel_efficiency,
        }


BENCHMARK_FIELDNAMES: tuple[str, ...] = tuple(BenchmarkResult.__dataclass_fields__)


@dataclass(frozen=True)
class StressBenchmarkResult:
    """One serial scaling measurement for a request and server-count pair."""

    server_count: int
    request_count: int
    trial_count: int
    worker_count: int
    repetitions: int
    mean_elapsed_seconds: float
    min_elapsed_seconds: float
    total_requests_simulated: int
    requests_per_second: float
    seconds_per_request: float
    server_context_statistic_cells: int
    slowdown: float

    def to_row(self) -> dict[str, int | float]:
        """Return a flat row suitable for the stress benchmark CSV."""
        return {
            "server_count": self.server_count,
            "request_count": self.request_count,
            "trial_count": self.trial_count,
            "worker_count": self.worker_count,
            "repetitions": self.repetitions,
            "mean_elapsed_seconds": self.mean_elapsed_seconds,
            "min_elapsed_seconds": self.min_elapsed_seconds,
            "total_requests_simulated": self.total_requests_simulated,
            "requests_per_second": self.requests_per_second,
            "seconds_per_request": self.seconds_per_request,
            "server_context_statistic_cells": self.server_context_statistic_cells,
            "slowdown": self.slowdown,
        }


STRESS_BENCHMARK_FIELDNAMES: tuple[str, ...] = tuple(
    StressBenchmarkResult.__dataclass_fields__
)


def get_benchmark_preset(name: str) -> BenchmarkPreset:
    """Return one named preset after validating its fixed measurement inputs."""
    try:
        preset = BENCHMARK_PRESETS[name]
    except KeyError as error:
        choices = ", ".join(BENCHMARK_PRESETS)
        raise BenchmarkConfigurationError(
            f"Unknown benchmark preset {name!r}; expected one of: {choices}"
        ) from error
    validate_benchmark_preset(preset)
    return preset


def validate_benchmark_preset(preset: BenchmarkPreset) -> None:
    """Reject incomplete or unbalanced benchmark inputs before execution."""
    if not preset.name:
        raise BenchmarkConfigurationError("benchmark preset name must be nonempty")
    if not preset.request_counts:
        raise BenchmarkConfigurationError("benchmark request counts must be nonempty")
    if not preset.worker_counts:
        raise BenchmarkConfigurationError("benchmark worker counts must be nonempty")
    if not preset.server_counts:
        raise BenchmarkConfigurationError("benchmark server counts must be nonempty")
    if preset.worker_counts[0] != 1:
        raise BenchmarkConfigurationError(
            "benchmark worker counts must begin with the serial 1-worker baseline"
        )
    if _is_not_positive_integer(preset.trial_count):
        raise BenchmarkConfigurationError("benchmark trial count must be positive")
    if _is_not_positive_integer(preset.repetitions):
        raise BenchmarkConfigurationError("benchmark repetitions must be positive")

    for request_count in preset.request_counts:
        if _is_not_positive_integer(request_count):
            raise BenchmarkConfigurationError("benchmark request counts must be positive")
        if request_count % len(WORKLOAD_CLASSES) != 0:
            raise BenchmarkConfigurationError(
                "benchmark request counts must be divisible by three"
            )
    for worker_count in preset.worker_counts:
        try:
            validate_worker_count(worker_count)
        except ValueError as error:
            raise BenchmarkConfigurationError(str(error)) from error
    for server_count in preset.server_counts:
        if _is_not_positive_integer(server_count):
            raise BenchmarkConfigurationError("benchmark server counts must be positive")
    if len(set(preset.server_counts)) != len(preset.server_counts):
        raise BenchmarkConfigurationError("benchmark server counts must be unique")
    if _is_stress_preset(preset) and preset.server_counts[0] != 3:
        raise BenchmarkConfigurationError(
            "stress benchmark server counts must begin with the 3-server baseline"
        )
    if _is_stress_preset(preset) and preset.worker_counts != (1,):
        raise BenchmarkConfigurationError(
            "stress benchmark currently supports only the serial 1-worker measurement"
        )


def build_benchmark_trial_tasks(
    request_count: int,
    trial_count: int,
    *,
    workload_seed: int = DEFAULT_WORKLOAD_SEED,
    contextual_backend: str = "python",
) -> tuple[TrialTask, ...]:
    """Build deterministic contextual heterogeneous trials for one scale."""
    _validate_request_count(request_count)
    if _is_not_positive_integer(trial_count):
        raise BenchmarkConfigurationError("benchmark trial count must be positive")
    if isinstance(workload_seed, bool) or not isinstance(workload_seed, int):
        raise BenchmarkConfigurationError("benchmark workload seed must be an integer")

    return tuple(
        TrialTask(
            experiment="heterogeneous",
            policy_id=BENCHMARK_POLICY_ID,
            seed=seed,
            policy_order=0,
            seed_order=seed,
            request_count=request_count,
            workload_seed=workload_seed,
            contextual_backend=contextual_backend,
        )
        for seed in range(trial_count)
    )


def build_stress_benchmark_trial_tasks(
    request_count: int,
    trial_count: int,
    server_count: int,
    *,
    workload_seed: int = DEFAULT_WORKLOAD_SEED,
    contextual_backend: str = "python",
) -> tuple[TrialTask, ...]:
    """Build deterministic larger-pool contextual trials for one scale."""
    _validate_request_count(request_count)
    if _is_not_positive_integer(trial_count):
        raise BenchmarkConfigurationError("benchmark trial count must be positive")
    if _is_not_positive_integer(server_count):
        raise BenchmarkConfigurationError("benchmark server count must be positive")
    if isinstance(workload_seed, bool) or not isinstance(workload_seed, int):
        raise BenchmarkConfigurationError("benchmark workload seed must be an integer")

    return tuple(
        TrialTask(
            experiment="heterogeneous_stress",
            policy_id=BENCHMARK_POLICY_ID,
            seed=seed,
            policy_order=0,
            seed_order=seed,
            request_count=request_count,
            workload_seed=workload_seed,
            server_count=server_count,
            contextual_backend=contextual_backend,
        )
        for seed in range(trial_count)
    )


def run_benchmark(
    preset_name: str = "quick",
    *,
    output_path: Path | None = None,
    print_output: bool = True,
) -> tuple[BenchmarkResult | StressBenchmarkResult, ...]:
    """Measure core execution for every fixed scale in a benchmark preset.

    The timed interval starts immediately before benchmark task construction
    and ends after the production executor has collected and restored trial
    results.  Workload construction happens inside each isolated trial.  It
    intentionally excludes correctness checks, result CSV writing, console
    formatting, aggregation, and plots.
    """
    preset = get_benchmark_preset(preset_name)
    if _is_stress_preset(preset):
        stress_output_path = (
            STRESS_BENCHMARK_RESULTS_PATH if output_path is None else output_path
        )
        return _run_stress_benchmark(
            preset, output_path=stress_output_path, print_output=print_output
        )

    standard_output_path = BENCHMARK_RESULTS_PATH if output_path is None else output_path
    _warm_up(preset)

    results: list[BenchmarkResult] = []
    for request_count in preset.request_counts:
        reference_results = _serial_reference_results(request_count, preset.trial_count)
        serial_min_elapsed_seconds: float | None = None

        for worker_count in preset.worker_counts:
            elapsed_seconds: list[float] = []
            for _ in range(preset.repetitions):
                elapsed, trial_results = _time_trial_execution(
                    request_count, preset.trial_count, worker_count
                )
                _verify_trial_results(
                    reference_results, trial_results, request_count, worker_count
                )
                elapsed_seconds.append(elapsed)

            if worker_count == 1:
                serial_min_elapsed_seconds = min(elapsed_seconds)
            if serial_min_elapsed_seconds is None:
                raise RuntimeError("benchmark serial baseline was not measured first")
            results.append(
                calculate_benchmark_result(
                    request_count=request_count,
                    trial_count=preset.trial_count,
                    worker_count=worker_count,
                    elapsed_seconds=elapsed_seconds,
                    serial_min_elapsed_seconds=serial_min_elapsed_seconds,
                )
            )

    write_benchmark_results(results, standard_output_path)
    if print_output:
        print(format_benchmark_metadata(preset))
        print()
        print(format_benchmark_table(results))
        print()
        print(f"Wrote benchmark measurements to {Path(standard_output_path)}")
    return tuple(results)


def calculate_benchmark_result(
    *,
    request_count: int,
    trial_count: int,
    worker_count: int,
    elapsed_seconds: Sequence[float],
    serial_min_elapsed_seconds: float,
) -> BenchmarkResult:
    """Calculate machine-independent metrics from supplied wall-clock samples.

    Minimum elapsed time is used for throughput, speedup, and efficiency to
    reduce the influence of transient system interruptions; mean elapsed time
    remains available in the reported result.
    """
    if _is_not_positive_integer(request_count):
        raise BenchmarkConfigurationError("benchmark request count must be positive")
    if _is_not_positive_integer(trial_count):
        raise BenchmarkConfigurationError("benchmark trial count must be positive")
    try:
        validate_worker_count(worker_count)
    except ValueError as error:
        raise BenchmarkConfigurationError(str(error)) from error
    if not elapsed_seconds or any(elapsed <= 0.0 for elapsed in elapsed_seconds):
        raise BenchmarkConfigurationError("benchmark elapsed times must be positive")
    if serial_min_elapsed_seconds <= 0.0:
        raise BenchmarkConfigurationError("serial elapsed time must be positive")

    min_elapsed_seconds = min(elapsed_seconds)
    total_requests_simulated = request_count * trial_count
    speedup = (
        1.0
        if worker_count == 1
        else serial_min_elapsed_seconds / min_elapsed_seconds
    )
    return BenchmarkResult(
        request_count=request_count,
        trial_count=trial_count,
        worker_count=worker_count,
        repetitions=len(elapsed_seconds),
        mean_elapsed_seconds=mean(elapsed_seconds),
        min_elapsed_seconds=min_elapsed_seconds,
        total_requests_simulated=total_requests_simulated,
        trials_per_second=trial_count / min_elapsed_seconds,
        requests_per_second=total_requests_simulated / min_elapsed_seconds,
        speedup=speedup,
        parallel_efficiency=speedup / worker_count,
    )


def _run_stress_benchmark(
    preset: BenchmarkPreset,
    *,
    output_path: Path,
    print_output: bool,
) -> tuple[StressBenchmarkResult, ...]:
    """Measure serial request/server scaling using the shared task executor."""
    _warm_up_stress(preset)

    results: list[StressBenchmarkResult] = []
    for request_count in preset.request_counts:
        three_server_min_elapsed_seconds: float | None = None
        for server_count in preset.server_counts:
            reference_results = _stress_reference_results(
                request_count, preset.trial_count, server_count
            )
            elapsed_seconds: list[float] = []
            for _ in range(preset.repetitions):
                elapsed, trial_results = _time_stress_trial_execution(
                    request_count,
                    preset.trial_count,
                    server_count,
                    worker_count=1,
                )
                _verify_stress_trial_results(
                    reference_results,
                    trial_results,
                    request_count,
                    server_count,
                )
                elapsed_seconds.append(elapsed)

            if server_count == 3:
                three_server_min_elapsed_seconds = min(elapsed_seconds)
            if three_server_min_elapsed_seconds is None:
                raise RuntimeError("stress 3-server baseline was not measured first")
            results.append(
                calculate_stress_benchmark_result(
                    server_count=server_count,
                    request_count=request_count,
                    trial_count=preset.trial_count,
                    worker_count=1,
                    elapsed_seconds=elapsed_seconds,
                    three_server_min_elapsed_seconds=three_server_min_elapsed_seconds,
                )
            )

    write_stress_benchmark_results(results, output_path)
    if print_output:
        print(format_stress_benchmark_metadata(preset))
        print()
        print(format_stress_benchmark_table(results))
        print()
        print(f"Wrote stress benchmark measurements to {Path(output_path)}")
    return tuple(results)


def calculate_stress_benchmark_result(
    *,
    server_count: int,
    request_count: int,
    trial_count: int,
    worker_count: int,
    elapsed_seconds: Sequence[float],
    three_server_min_elapsed_seconds: float,
) -> StressBenchmarkResult:
    """Calculate serial scaling metrics from supplied wall-clock samples."""
    if _is_not_positive_integer(server_count):
        raise BenchmarkConfigurationError("benchmark server count must be positive")
    if _is_not_positive_integer(request_count):
        raise BenchmarkConfigurationError("benchmark request count must be positive")
    if _is_not_positive_integer(trial_count):
        raise BenchmarkConfigurationError("benchmark trial count must be positive")
    try:
        validate_worker_count(worker_count)
    except ValueError as error:
        raise BenchmarkConfigurationError(str(error)) from error
    if not elapsed_seconds or any(elapsed <= 0.0 for elapsed in elapsed_seconds):
        raise BenchmarkConfigurationError("benchmark elapsed times must be positive")
    if three_server_min_elapsed_seconds <= 0.0:
        raise BenchmarkConfigurationError("3-server elapsed time must be positive")

    min_elapsed_seconds = min(elapsed_seconds)
    total_requests_simulated = request_count * trial_count
    return StressBenchmarkResult(
        server_count=server_count,
        request_count=request_count,
        trial_count=trial_count,
        worker_count=worker_count,
        repetitions=len(elapsed_seconds),
        mean_elapsed_seconds=mean(elapsed_seconds),
        min_elapsed_seconds=min_elapsed_seconds,
        total_requests_simulated=total_requests_simulated,
        requests_per_second=total_requests_simulated / min_elapsed_seconds,
        seconds_per_request=min_elapsed_seconds / total_requests_simulated,
        server_context_statistic_cells=server_count * len(WORKLOAD_CLASSES),
        slowdown=min_elapsed_seconds / three_server_min_elapsed_seconds,
    )


def write_benchmark_results(
    results: Iterable[BenchmarkResult], path: Path) -> None:
    """Write one noncanonical, timestamp-free row per benchmark measurement."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=BENCHMARK_FIELDNAMES, lineterminator="\n"
        )
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_row())


def write_stress_benchmark_results(
    results: Iterable[StressBenchmarkResult], path: Path
) -> None:
    """Write local stress measurements separately from normal benchmarks."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=STRESS_BENCHMARK_FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_row())


def format_benchmark_metadata(preset: BenchmarkPreset) -> str:
    """Return concise, non-identifying execution context for the measurement."""
    logical_cpu_count = os.cpu_count()
    cpu_count_label = str(logical_cpu_count) if logical_cpu_count is not None else "unknown"
    return "\n".join(
        (
            "Benchmark metadata:",
            f"  Python: {platform.python_version()}",
            f"  Platform: {platform.system()} {platform.release()}",
            f"  Logical CPUs: {cpu_count_label}",
            f"  Preset: {preset.name}",
            f"  Policy: {BENCHMARK_POLICY_NAME}",
            f"  Repetitions: {preset.repetitions}",
        )
    )


def format_stress_benchmark_metadata(preset: BenchmarkPreset) -> str:
    """Return compact measurement context specific to resource-pool scaling."""
    logical_cpu_count = os.cpu_count()
    cpu_count_label = str(logical_cpu_count) if logical_cpu_count is not None else "unknown"
    return "\n".join(
        (
            "Stress benchmark metadata:",
            f"  Python: {platform.python_version()}",
            f"  Platform: {platform.system()} {platform.release()}",
            f"  Logical CPUs: {cpu_count_label}",
            f"  Preset: {preset.name}",
            f"  Policy: {BENCHMARK_POLICY_NAME}",
            f"  Servers: {', '.join(str(count) for count in preset.server_counts)}",
            f"  Repetitions: {preset.repetitions}",
            "  Server-context statistic cells: server count x 3 workload classes",
        )
    )


def format_benchmark_table(results: Sequence[BenchmarkResult]) -> str:
    """Render benchmark rows without a table-formatting dependency."""
    header = (
        f"{'Requests':>8} {'Trials':>7} {'Workers':>8} {'Mean(s)':>9} {'Min(s)':>8} "
        f"{'Speedup':>8} {'Efficiency':>10} {'Requests/s':>12}"
    )
    rows = [header]
    for result in results:
        rows.append(
            f"{result.request_count:>8} {result.trial_count:>7} "
            f"{result.worker_count:>8} {result.mean_elapsed_seconds:>9.3f} "
            f"{result.min_elapsed_seconds:>8.3f} {result.speedup:>7.2f}x "
            f"{result.parallel_efficiency:>9.0%} "
            f"{result.requests_per_second:>12.1f}"
        )
    return "\n".join(rows)


def format_stress_benchmark_table(results: Sequence[StressBenchmarkResult]) -> str:
    """Render compact serial server-scaling rows without extra dependencies."""
    header = (
        f"{'Requests':>8} {'Servers':>8} {'Trials':>7} {'Workers':>8} "
        f"{'Mean(s)':>9} {'Min(s)':>8} {'us/req':>10} {'Requests/s':>12} "
        f"{'Slowdown':>9} {'Cells':>7}"
    )
    rows = [header]
    for result in results:
        rows.append(
            f"{result.request_count:>8} {result.server_count:>8} "
            f"{result.trial_count:>7} {result.worker_count:>8} "
            f"{result.mean_elapsed_seconds:>9.3f} {result.min_elapsed_seconds:>8.3f} "
            f"{result.seconds_per_request * 1_000_000:>10.2f} "
            f"{result.requests_per_second:>12.1f} {result.slowdown:>8.2f}x "
            f"{result.server_context_statistic_cells:>7}"
        )
    return "\n".join(rows)


def _warm_up(preset: BenchmarkPreset) -> None:
    """Exercise each selected executor path with one small unmeasured trial."""
    warm_up_request_count = min(preset.request_counts)
    warm_up_tasks = build_benchmark_trial_tasks(warm_up_request_count, trial_count=1)
    for worker_count in preset.worker_counts:
        execute_trial_tasks(warm_up_tasks, worker_count)


def _warm_up_stress(preset: BenchmarkPreset) -> None:
    """Exercise larger-pool construction and the serial executor untimed."""
    warm_up_request_count = min(preset.request_counts)
    for server_count in preset.server_counts:
        warm_up_tasks = build_stress_benchmark_trial_tasks(
            warm_up_request_count,
            trial_count=1,
            server_count=server_count,
        )
        execute_trial_tasks(warm_up_tasks, workers=1)


def _serial_reference_results(
    request_count: int, trial_count: int
) -> tuple[TrialResult, ...]:
    """Create an untimed deterministic reference for benchmark correctness."""
    tasks = build_benchmark_trial_tasks(request_count, trial_count)
    return tuple(execute_trial_tasks(tasks, workers=1))


def _stress_reference_results(
    request_count: int, trial_count: int, server_count: int
) -> tuple[StressTrialResult, ...]:
    """Create an untimed deterministic reference for stress correctness."""
    tasks = build_stress_benchmark_trial_tasks(
        request_count, trial_count, server_count
    )
    results = execute_trial_tasks(tasks, workers=1)
    if not all(isinstance(result, StressTrialResult) for result in results):
        raise RuntimeError("stress executor returned a non-stress trial result")
    return tuple(result for result in results if isinstance(result, StressTrialResult))


def _time_trial_execution(
    request_count: int, trial_count: int, worker_count: int
) -> tuple[float, tuple[TrialResult, ...]]:
    """Time task construction through ordered result collection only."""
    started_at = perf_counter()
    tasks = build_benchmark_trial_tasks(request_count, trial_count)
    trial_results = tuple(execute_trial_tasks(tasks, workers=worker_count))
    return perf_counter() - started_at, trial_results


def _time_stress_trial_execution(
    request_count: int,
    trial_count: int,
    server_count: int,
    *,
    worker_count: int,
) -> tuple[float, tuple[StressTrialResult, ...]]:
    """Time stress task construction through ordered result collection only."""
    started_at = perf_counter()
    tasks = build_stress_benchmark_trial_tasks(
        request_count, trial_count, server_count
    )
    results = execute_trial_tasks(tasks, workers=worker_count)
    elapsed_seconds = perf_counter() - started_at
    if not all(isinstance(result, StressTrialResult) for result in results):
        raise RuntimeError("stress executor returned a non-stress trial result")
    return elapsed_seconds, tuple(
        result for result in results if isinstance(result, StressTrialResult)
    )


def _verify_trial_results(
    reference_results: tuple[TrialResult, ...],
    trial_results: tuple[TrialResult, ...],
    request_count: int,
    worker_count: int,
) -> None:
    """Fail closed if an execution path changes deterministic trial data."""
    if trial_results != reference_results:
        raise RuntimeError(
            "benchmark trial results differed from the serial reference "
            f"for {request_count} requests with {worker_count} worker(s)"
        )


def _verify_stress_trial_results(
    reference_results: tuple[StressTrialResult, ...],
    trial_results: tuple[StressTrialResult, ...],
    request_count: int,
    server_count: int,
) -> None:
    """Validate larger-pool routing and determinism outside the timed region."""
    if trial_results != reference_results:
        raise RuntimeError(
            "stress trial results differed from the serial reference "
            f"for {request_count} requests with {server_count} servers"
        )
    for result in trial_results:
        if len(result.server_ids) != server_count:
            raise RuntimeError("stress trial did not construct the requested servers")
        if len(set(result.server_ids)) != server_count:
            raise RuntimeError("stress trial server IDs were not unique")
        if result.server_ids != tuple(range(server_count)):
            raise RuntimeError("stress trial server ordering was not deterministic")
        if len(result.server_request_counts) != server_count:
            raise RuntimeError("stress trial routing counts did not cover every server")
        if sum(result.server_request_counts) != request_count:
            raise RuntimeError("stress trial did not route every request exactly once")


def _is_stress_preset(preset: BenchmarkPreset) -> bool:
    """Return whether this preset varies the resource-pool size."""
    return preset.server_counts != (3,)


def _validate_request_count(request_count: int) -> None:
    """Require an exactly balanced, positive heterogeneous workload size."""
    if _is_not_positive_integer(request_count):
        raise BenchmarkConfigurationError("benchmark request count must be positive")
    if request_count % len(WORKLOAD_CLASSES) != 0:
        raise BenchmarkConfigurationError(
            "benchmark request count must be divisible by three"
        )


def _is_not_positive_integer(value: object) -> bool:
    """Return whether a value is not a positive ordinary integer."""
    return isinstance(value, bool) or not isinstance(value, int) or value < 1
