"""Focused measurements for the optional native contextual scoring kernel.

These measurements are intentionally separate from the existing benchmark:
the kernel benchmark isolates the complete Python-call-to-C++-return cost,
while the stress benchmark measures the unchanged simulator end to end.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import log, sqrt
import random
from time import perf_counter
from types import SimpleNamespace

from .benchmark import build_stress_benchmark_trial_tasks
from .models import Request, WorkloadClass
from .native import (
    NATIVE_AVAILABLE,
    _native_select_server_index_prepared,
    native_select_server_index,
)
from .policies import ContextualQueueAwareUCBPolicy
from .runner import execute_trial_tasks

DEFAULT_KERNEL_SERVER_COUNTS = (3, 10, 30, 100, 300)
DEFAULT_STRESS_SERVER_COUNTS = (3, 10, 30, 100)


@dataclass(frozen=True)
class KernelBenchmarkResult:
    """A minimum-time full-call measurement for one scoring implementation."""

    server_count: int
    calls_per_measurement: int
    repetitions: int
    python_seconds_per_selection: float
    native_seconds_per_selection: float
    python_selections_per_second: float
    native_selections_per_second: float
    native_speedup: float


@dataclass(frozen=True)
class NativeBoundaryBenchmarkResult:
    """Approximate components of one production native normal-path selection."""

    server_count: int
    calls_per_measurement: int
    repetitions: int
    full_native_policy_seconds_per_selection: float
    reconstructed_inputs_seconds_per_selection: float
    input_preparation_seconds_per_selection: float
    raw_validating_native_seconds_per_selection: float
    prepared_native_seconds_per_selection: float
    post_call_bookkeeping_seconds_per_selection: float


@dataclass(frozen=True)
class NativeStressBenchmarkResult:
    """Comparable serial stress measurements for Python and native backends."""

    server_count: int
    request_count: int
    trial_count: int
    repetitions: int
    python_min_elapsed_seconds: float
    native_min_elapsed_seconds: float
    python_seconds_per_request: float
    native_seconds_per_request: float
    python_requests_per_second: float
    native_requests_per_second: float
    native_speedup: float


def run_kernel_benchmark(
    *,
    server_counts: Sequence[int] = DEFAULT_KERNEL_SERVER_COUNTS,
    calls_per_measurement: int = 20_000,
    repetitions: int = 3,
) -> tuple[KernelBenchmarkResult, ...]:
    """Measure exact selector calls on deterministic prepared numeric inputs.

    State preparation is excluded because neither production selector rebuilds
    policy state for every normal-path decision. The native timing includes
    wrapper invocation, Python-list traversal, scalar conversion, validation,
    the C++ scan, and return to Python.
    """
    _require_native()
    _validate_measurement_inputs(server_counts, calls_per_measurement, repetitions)

    results: list[KernelBenchmarkResult] = []
    for server_count in server_counts:
        means, observation_counts, outstanding_counts = _prepared_kernel_inputs(
            server_count
        )
        total_context_observations = sum(observation_counts)
        alpha = 0.65
        python_selector = lambda: _python_select_server_index(
            means,
            observation_counts,
            outstanding_counts,
            total_context_observations,
            alpha,
        )
        native_selector = lambda: native_select_server_index(
            means,
            observation_counts,
            outstanding_counts,
            total_context_observations,
            alpha,
        )
        expected_index = python_selector()
        if native_selector() != expected_index:
            raise RuntimeError("native kernel did not match the Python selector")

        # One unmeasured call keeps the first timed call out of import/cache noise.
        python_selector()
        native_selector()
        python_elapsed = _minimum_elapsed(
            python_selector, calls_per_measurement, repetitions
        )
        native_elapsed = _minimum_elapsed(
            native_selector, calls_per_measurement, repetitions
        )
        python_seconds_per_selection = python_elapsed / calls_per_measurement
        native_seconds_per_selection = native_elapsed / calls_per_measurement
        results.append(
            KernelBenchmarkResult(
                server_count=server_count,
                calls_per_measurement=calls_per_measurement,
                repetitions=repetitions,
                python_seconds_per_selection=python_seconds_per_selection,
                native_seconds_per_selection=native_seconds_per_selection,
                python_selections_per_second=1.0 / python_seconds_per_selection,
                native_selections_per_second=1.0 / native_seconds_per_selection,
                native_speedup=(
                    python_seconds_per_selection / native_seconds_per_selection
                ),
            )
        )
    return tuple(results)


def run_native_boundary_benchmark(
    *,
    server_counts: Sequence[int] = DEFAULT_KERNEL_SERVER_COUNTS,
    calls_per_measurement: int = 20_000,
    repetitions: int = 3,
) -> tuple[NativeBoundaryBenchmarkResult, ...]:
    """Measure production-boundary components on deterministic warm state.

    The mean and count inputs are the policy's stable Python-owned rows. Input
    preparation therefore measures the visible-load buffer refresh, row lookup,
    total-count calculation, and small result tuple used by production code.
    A reconstructing comparison retains the former three-list shape only in
    this developer benchmark; it is not a production code path.
    ``raw_validating`` retains the public function's defensive validation;
    ``prepared`` is the policy's trusted, list-only entry point and includes
    pybind11 dispatch, scalar conversion, and the C++ score scan. The latter
    is an upper bound for native scoring because those parts are not separately
    timed inside the extension.
    """
    _require_native()
    _validate_measurement_inputs(server_counts, calls_per_measurement, repetitions)

    results: list[NativeBoundaryBenchmarkResult] = []
    for server_count in server_counts:
        policy, servers = _prepared_native_policy_state(server_count)
        workload_index = policy._workload_index(WorkloadClass.MEDIUM)
        means, observation_counts, outstanding_counts, total_context_observations = (
            policy._prepare_native_inputs(servers, workload_index)
        )

        raw_validating_selector = lambda: native_select_server_index(
            means,
            observation_counts,
            outstanding_counts,
            total_context_observations,
            policy.alpha,
        )
        prepared_selector = lambda: _native_select_server_index_prepared(
            means,
            observation_counts,
            outstanding_counts,
            total_context_observations,
            policy.alpha,
        )
        if raw_validating_selector() != prepared_selector():
            raise RuntimeError("prepared native selector did not match public selector")

        reconstructed_inputs_seconds_per_selection = _minimum_elapsed(
            lambda: _reconstruct_native_inputs(
                means, observation_counts, servers
            ),
            calls_per_measurement,
            repetitions,
        ) / calls_per_measurement
        input_preparation_seconds_per_selection = _minimum_elapsed(
            lambda: policy._prepare_native_inputs(servers, workload_index)[3],
            calls_per_measurement,
            repetitions,
        ) / calls_per_measurement
        raw_validating_native_seconds_per_selection = _minimum_elapsed(
            raw_validating_selector,
            calls_per_measurement,
            repetitions,
        ) / calls_per_measurement
        prepared_native_seconds_per_selection = _minimum_elapsed(
            prepared_selector,
            calls_per_measurement,
            repetitions,
        ) / calls_per_measurement
        full_native_policy_seconds_per_selection = _minimum_elapsed_from_factory(
            lambda: _full_native_selection_selector(server_count, calls_per_measurement),
            calls_per_measurement,
            repetitions,
        ) / calls_per_measurement
        post_call_bookkeeping_seconds_per_selection = _minimum_elapsed_from_factory(
            lambda: _post_call_bookkeeping_selector(server_count, calls_per_measurement),
            calls_per_measurement,
            repetitions,
        ) / calls_per_measurement
        results.append(
            NativeBoundaryBenchmarkResult(
                server_count=server_count,
                calls_per_measurement=calls_per_measurement,
                repetitions=repetitions,
                full_native_policy_seconds_per_selection=(
                    full_native_policy_seconds_per_selection
                ),
                reconstructed_inputs_seconds_per_selection=(
                    reconstructed_inputs_seconds_per_selection
                ),
                input_preparation_seconds_per_selection=(
                    input_preparation_seconds_per_selection
                ),
                raw_validating_native_seconds_per_selection=(
                    raw_validating_native_seconds_per_selection
                ),
                prepared_native_seconds_per_selection=(
                    prepared_native_seconds_per_selection
                ),
                post_call_bookkeeping_seconds_per_selection=(
                    post_call_bookkeeping_seconds_per_selection
                ),
            )
        )
    return tuple(results)


def run_native_stress_benchmark(
    *,
    request_count: int = 60_000,
    trial_count: int = 10,
    server_counts: Sequence[int] = DEFAULT_STRESS_SERVER_COUNTS,
    repetitions: int = 2,
) -> tuple[NativeStressBenchmarkResult, ...]:
    """Measure unchanged serial stress simulations with each scoring backend.

    Each measured sample constructs normal per-trial policy state because that
    is part of an actual simulator run. Results from every measured Python and
    native execution must match exactly before timings are returned.
    """
    _require_native()
    _validate_measurement_inputs(server_counts, trial_count, repetitions)
    if request_count < 1 or request_count % 3 != 0:
        raise ValueError("request_count must be positive and divisible by three")

    results: list[NativeStressBenchmarkResult] = []
    for server_count in server_counts:
        python_results: tuple[object, ...] | None = None
        native_results: tuple[object, ...] | None = None
        python_samples: list[float] = []
        native_samples: list[float] = []
        # Alternate execution order so a consistently first or second sample
        # does not own all transient cache, clock, or thermal effects.
        for repetition in range(repetitions):
            backend_order = (
                ("python", "native")
                if repetition % 2 == 0
                else ("native", "python")
            )
            for contextual_backend in backend_order:
                elapsed, measured_results = _time_stress_execution(
                    request_count,
                    trial_count,
                    server_count,
                    contextual_backend,
                )
                if contextual_backend == "python":
                    if python_results is None:
                        python_results = measured_results
                    elif measured_results != python_results:
                        raise RuntimeError(
                            "Python stress benchmark was not deterministic"
                        )
                    python_samples.append(elapsed)
                else:
                    if native_results is None:
                        native_results = measured_results
                    elif measured_results != native_results:
                        raise RuntimeError(
                            "native stress benchmark was not deterministic"
                        )
                    native_samples.append(elapsed)
            if native_results != python_results:
                raise RuntimeError(
                    "native stress trial results differed from the Python backend "
                    f"for {server_count} servers"
                )

        python_min_elapsed_seconds = min(python_samples)
        native_min_elapsed_seconds = min(native_samples)
        total_requests = request_count * trial_count
        results.append(
            NativeStressBenchmarkResult(
                server_count=server_count,
                request_count=request_count,
                trial_count=trial_count,
                repetitions=repetitions,
                python_min_elapsed_seconds=python_min_elapsed_seconds,
                native_min_elapsed_seconds=native_min_elapsed_seconds,
                python_seconds_per_request=python_min_elapsed_seconds / total_requests,
                native_seconds_per_request=native_min_elapsed_seconds / total_requests,
                python_requests_per_second=total_requests / python_min_elapsed_seconds,
                native_requests_per_second=total_requests / native_min_elapsed_seconds,
                native_speedup=python_min_elapsed_seconds / native_min_elapsed_seconds,
            )
        )
    return tuple(results)


def _prepared_kernel_inputs(
    server_count: int,
) -> tuple[list[float], list[int], list[int]]:
    """Create one deterministic non-tie candidate set for a server count."""
    if server_count < 1:
        raise ValueError("server_counts must contain positive values")
    return (
        [0.2 + ((17 * index) % 97) / 31.0 for index in range(server_count)],
        [1 + ((11 * index) % 53) for index in range(server_count)],
        [(7 * index) % 19 for index in range(server_count)],
    )


def _prepared_native_policy_state(
    server_count: int,
) -> tuple[ContextualQueueAwareUCBPolicy, list[SimpleNamespace]]:
    """Build deterministic normal-path policy state without simulator work."""
    means, observation_counts, outstanding_counts = _prepared_kernel_inputs(server_count)
    servers = [
        SimpleNamespace(
            config=SimpleNamespace(server_id=10_000 + index),
            state=SimpleNamespace(total_requests_in_system=outstanding_counts[index]),
        )
        for index in range(server_count)
    ]
    policy = ContextualQueueAwareUCBPolicy(alpha=0.65, backend="native")
    policy._initialize_contextual_storage(servers)
    for workload_index in range(len(WorkloadClass)):
        policy._selection_counts[workload_index][:] = [1] * server_count
        policy._observation_counts[workload_index][:] = observation_counts
        policy._estimated_mean_service_times[workload_index][:] = means
    return policy, servers


def _reconstruct_native_inputs(
    means: list[float],
    observation_counts: list[int],
    servers: Sequence[SimpleNamespace],
) -> tuple[list[float], list[int], list[int], int]:
    """Recreate the former per-call list work for a local comparison only."""
    total_context_observations = 0
    for observation_count in observation_counts:
        total_context_observations += observation_count
    return (
        [means[index] for index in range(len(servers))],
        [observation_counts[index] for index in range(len(servers))],
        [server.state.total_requests_in_system for server in servers],
        total_context_observations,
    )


def _full_native_selection_selector(
    server_count: int, calls_per_measurement: int
) -> Callable[[], int]:
    """Return a warm production selector with requests allocated out of band."""
    policy, servers = _prepared_native_policy_state(server_count)
    requests = tuple(
        Request(
            request_id=request_id,
            arrival_time=0.0,
            workload_class=WorkloadClass.MEDIUM,
        )
        for request_id in range(calls_per_measurement)
    )
    request_index = 0
    rng = random.Random(0)

    def select() -> int:
        nonlocal request_index
        request = requests[request_index]
        request_index += 1
        return policy.select_server(request, servers, rng)

    return select


def _post_call_bookkeeping_selector(
    server_count: int, calls_per_measurement: int
) -> Callable[[], int]:
    """Return only the Python bookkeeping that follows a native result."""
    policy, _ = _prepared_native_policy_state(server_count)
    requests = tuple(
        Request(
            request_id=request_id,
            arrival_time=0.0,
            workload_class=WorkloadClass.MEDIUM,
        )
        for request_id in range(calls_per_measurement)
    )
    request_index = 0
    workload_index = policy._workload_index(WorkloadClass.MEDIUM)

    def record() -> int:
        nonlocal request_index
        request = requests[request_index]
        request_index += 1
        return policy._record_selection(0, request, workload_index)

    return record


def _python_select_server_index(
    means: Sequence[float],
    observation_counts: Sequence[int],
    outstanding_counts: Sequence[int],
    total_context_observations: int,
    alpha: float,
) -> int:
    """Retain the policy's exact normal-path Python numerical scan."""
    log_total_context_observations = log(total_context_observations)
    selected_index = 0
    best_predicted_latency = float("inf")
    for index in range(len(means)):
        bonus = alpha * sqrt(
            2.0 * log_total_context_observations / observation_counts[index]
        )
        optimistic_service_time = max(means[index] - bonus, 1e-9)
        predicted_latency = (outstanding_counts[index] + 1) * optimistic_service_time
        if predicted_latency < best_predicted_latency:
            selected_index = index
            best_predicted_latency = predicted_latency
    return selected_index


def _time_stress_execution(
    request_count: int,
    trial_count: int,
    server_count: int,
    contextual_backend: str,
) -> tuple[float, tuple[object, ...]]:
    """Time one full serial task construction and simulation pass."""
    started_at = perf_counter()
    tasks = build_stress_benchmark_trial_tasks(
        request_count,
        trial_count,
        server_count,
        contextual_backend=contextual_backend,
    )
    results = tuple(execute_trial_tasks(tasks, workers=1))
    return perf_counter() - started_at, results


def _minimum_elapsed(
    selector: Callable[[], int], calls_per_measurement: int, repetitions: int
) -> float:
    """Return the lowest complete batch time without timing setup work."""
    elapsed_samples: list[float] = []
    for _ in range(repetitions):
        started_at = perf_counter()
        for _ in range(calls_per_measurement):
            selector()
        elapsed_samples.append(perf_counter() - started_at)
    return min(elapsed_samples)


def _minimum_elapsed_from_factory(
    selector_factory: Callable[[], Callable[[], object]],
    calls_per_measurement: int,
    repetitions: int,
) -> float:
    """Time selectors that need clean mutable policy state per repetition."""
    elapsed_samples: list[float] = []
    for _ in range(repetitions):
        selector = selector_factory()
        started_at = perf_counter()
        for _ in range(calls_per_measurement):
            selector()
        elapsed_samples.append(perf_counter() - started_at)
    return min(elapsed_samples)


def _validate_measurement_inputs(
    server_counts: Sequence[int], calls_or_trials: int, repetitions: int
) -> None:
    """Reject zero or malformed fixed benchmark measurement inputs."""
    if not server_counts or any(
        isinstance(count, bool) or not isinstance(count, int) or count < 1
        for count in server_counts
    ):
        raise ValueError("server_counts must contain positive integers")
    if isinstance(calls_or_trials, bool) or not isinstance(calls_or_trials, int):
        raise TypeError("calls_per_measurement and trial_count must be integers")
    if calls_or_trials < 1:
        raise ValueError("calls_per_measurement and trial_count must be positive")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise TypeError("repetitions must be an integer")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")


def _require_native() -> None:
    """Make native-only measurement failure clear rather than silently falling back."""
    if not NATIVE_AVAILABLE:
        raise RuntimeError(
            "native benchmark requires the compiled optional extension; "
            "install with a C++ compiler and pybind11"
        )
