"""Parity coverage for the optional native Contextual Queue-Aware UCB kernel."""

from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from adaptive_resource_lab.benchmark import build_stress_benchmark_trial_tasks
from adaptive_resource_lab.heterogeneous import (
    CONTEXTUAL_QUEUE_AWARE_UCB_NAME,
    build_requests,
    build_server_configs,
    build_stress_server_configs,
    run_trials,
)
from adaptive_resource_lab.metrics import MetricsCollector
from adaptive_resource_lab.models import Request, RequestOutcome, WorkloadClass
from adaptive_resource_lab.native import NATIVE_AVAILABLE, native_select_server_index
from adaptive_resource_lab.native_benchmark import (
    run_kernel_benchmark,
    run_native_boundary_benchmark,
    run_native_stress_benchmark,
)
from adaptive_resource_lab.policies import ContextualQueueAwareUCBPolicy
from adaptive_resource_lab.runner import execute_trial_tasks
from adaptive_resource_lab.simulator import Simulator


pytestmark = pytest.mark.skipif(
    not NATIVE_AVAILABLE,
    reason="optional C++ extension is not built",
)


def _python_select_server_index(
    means: list[float],
    observation_counts: list[int],
    outstanding_counts: list[int],
    total_context_observations: int,
    alpha: float,
) -> int:
    """Independent exact normal-path oracle for primitive kernel inputs."""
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


def _request(request_id: int, workload_class: WorkloadClass) -> Request:
    """Construct one minimal contextual request for direct policy tests."""
    return Request(
        request_id=request_id,
        arrival_time=0.0,
        workload_class=workload_class,
    )


def _outcome(server_id: int, service_time: float, request_id: int) -> RequestOutcome:
    """Construct one delayed-feedback outcome without simulator side effects."""
    return RequestOutcome(
        request_id=request_id,
        server_id=server_id,
        start_time=0.0,
        completion_time=service_time,
        queue_delay=0.0,
        service_time=service_time,
        cost=0.0,
        succeeded=True,
    )


@pytest.mark.parametrize("server_count", (3, 10, 30, 100))
@pytest.mark.parametrize("workload_class", tuple(WorkloadClass))
def test_native_kernel_matches_generated_exact_normal_path_states(
    server_count: int, workload_class: WorkloadClass
) -> None:
    """Cover 288 deterministic primitive states across classes and pool sizes."""
    seed = 20_260_728 + 100 * server_count + tuple(WorkloadClass).index(workload_class)
    generator = random.Random(seed)
    for case in range(24):
        means = [10 ** generator.uniform(-8.0, 1.0) for _ in range(server_count)]
        observation_counts = [generator.randrange(1, 200) for _ in range(server_count)]
        outstanding_counts = [generator.randrange(0, 30) for _ in range(server_count)]
        alpha = (0.0, 1.0, 0.25, 0.65)[case % 4]
        total_context_observations = sum(observation_counts)

        assert native_select_server_index(
            means,
            observation_counts,
            outstanding_counts,
            total_context_observations,
            alpha,
        ) == _python_select_server_index(
            means,
            observation_counts,
            outstanding_counts,
            total_context_observations,
            alpha,
        )


@pytest.mark.parametrize(
    ("means", "counts", "outstanding", "total", "alpha", "expected_index"),
    [
        ([1.0, 1.0, 1.0], [5, 5, 5], [2, 2, 2], 15, 0.0, 0),
        ([1.0, 1.0 + 1e-12, 1.0 + 2e-12], [5, 5, 5], [0, 0, 0], 15, 0.0, 0),
        ([1e-12, 1e-13, 3.0], [4, 4, 4], [1, 1, 1], 12, 1.0, 0),
        ([0.5, 4.0, 1.0], [100, 1, 2], [20, 0, 0], 103, 0.7, 2),
    ],
)
def test_native_kernel_preserves_ties_near_ties_floor_and_congestion(
    means: list[float],
    counts: list[int],
    outstanding: list[int],
    total: int,
    alpha: float,
    expected_index: int,
) -> None:
    assert _python_select_server_index(means, counts, outstanding, total, alpha) == expected_index
    assert native_select_server_index(means, counts, outstanding, total, alpha) == expected_index


@pytest.mark.parametrize(
    ("means", "counts", "outstanding", "total", "alpha", "message"),
    [
        ([], [], [], 1, 0.0, "means"),
        ([1.0], [1, 2], [0], 1, 0.0, "equal lengths"),
        ([1.0], [0], [0], 1, 0.0, "positive"),
        ([1.0], [1], [-1], 1, 0.0, "nonnegative"),
        ([float("nan")], [1], [0], 1, 0.0, "finite"),
        ([1.0], [1], [0], 0, 0.0, "positive"),
        ([1.0], [1], [0], 1, float("inf"), "finite"),
    ],
)
def test_native_kernel_validates_its_public_input_contract(
    means: list[float],
    counts: list[int],
    outstanding: list[int],
    total: int,
    alpha: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        native_select_server_index(means, counts, outstanding, total, alpha)


@pytest.mark.parametrize("server_count", (3, 10, 30, 100))
def test_policy_backends_match_states_feedback_diagnostics_and_reset(
    server_count: int,
) -> None:
    """Exercise policy bookkeeping around repeated normal-path decisions."""
    server_ids = tuple(100 + 7 * index for index in range(server_count))
    servers = [
        SimpleNamespace(
            config=SimpleNamespace(server_id=server_id),
            state=SimpleNamespace(total_requests_in_system=index % 5),
        )
        for index, server_id in enumerate(server_ids)
    ]
    python_policy = ContextualQueueAwareUCBPolicy(
        alpha=0.65, collect_candidate_evaluations=True, backend="python"
    )
    native_policy = ContextualQueueAwareUCBPolicy(
        alpha=0.65, collect_candidate_evaluations=True, backend="native"
    )
    for policy in (python_policy, native_policy):
        policy._initialize_contextual_storage(servers)
        for server_index in range(server_count):
            for workload_index in range(3):
                policy._selection_counts[workload_index][server_index] = 2
                policy._observation_counts[workload_index][server_index] = (
                    1 + (server_index + workload_index) % 7
                )
                policy._estimated_mean_service_times[workload_index][server_index] = (
                    0.2 + (3 * server_index + workload_index) / 19.0
                )

    for request_id, workload_class in enumerate(WorkloadClass):
        for index, server in enumerate(servers):
            server.state.total_requests_in_system = (request_id + 3 * index) % 9
        request = _request(request_id, workload_class)
        python_index = python_policy.select_server(request, servers, random.Random(0))
        native_index = native_policy.select_server(request, servers, random.Random(0))
        assert native_index == python_index
        outcome = _outcome(
            server_ids[python_index], 0.3 + request_id / 10, request_id
        )
        python_policy.observe(outcome)
        native_policy.observe(outcome)
        assert native_policy.selection_counts == python_policy.selection_counts
        assert native_policy.observation_counts == python_policy.observation_counts
        assert (
            native_policy.estimated_mean_service_times
            == python_policy.estimated_mean_service_times
        )
        assert native_policy.pending_request_contexts == python_policy.pending_request_contexts
        assert (
            native_policy.candidate_evaluation_diagnostics
            == python_policy.candidate_evaluation_diagnostics
        )

    native_policy.reset()
    python_policy.reset()
    assert native_policy.selection_counts == python_policy.selection_counts == {}
    assert native_policy.observation_counts == python_policy.observation_counts == {}
    assert native_policy.pending_request_contexts == python_policy.pending_request_contexts == {}
    assert native_policy.candidate_evaluation_diagnostics == (
        python_policy.candidate_evaluation_diagnostics
    )


def test_native_policy_reuses_context_rows_and_refreshes_outstanding_buffer() -> None:
    """The reusable input lists remain Python-owned and cannot become stale."""
    servers = [
        SimpleNamespace(
            config=SimpleNamespace(server_id=40 + index),
            state=SimpleNamespace(total_requests_in_system=index),
        )
        for index in range(3)
    ]
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0, backend="native")
    policy._initialize_contextual_storage(servers)
    medium_index = policy._workload_index(WorkloadClass.MEDIUM)
    large_index = policy._workload_index(WorkloadClass.LARGE)
    policy._selection_counts[medium_index][:] = [1, 1, 1]
    policy._observation_counts[medium_index][:] = [2, 3, 4]
    policy._estimated_mean_service_times[medium_index][:] = [1.0, 2.0, 3.0]
    mean_row = policy._estimated_mean_service_times[medium_index]
    count_row = policy._observation_counts[medium_index]
    outstanding_buffer = policy._native_outstanding_counts

    means, counts, outstanding, total = policy._prepare_native_inputs(
        servers, medium_index
    )
    assert means is mean_row
    assert counts is count_row
    assert outstanding is outstanding_buffer
    assert outstanding == [0, 1, 2]
    assert total == 9

    assert policy.select_server(_request(1, WorkloadClass.MEDIUM), servers, random.Random(0)) == 0
    servers[0].state.total_requests_in_system = 5
    servers[1].state.total_requests_in_system = 0
    servers[2].state.total_requests_in_system = 3
    assert policy.select_server(_request(2, WorkloadClass.MEDIUM), servers, random.Random(0)) == 1
    assert policy._native_outstanding_counts is outstanding_buffer
    assert outstanding_buffer == [5, 0, 3]

    policy.observe(_outcome(41, 1.5, request_id=2))
    assert count_row == [2, 4, 4]
    assert mean_row == [1.0, 1.875, 3.0]
    assert policy._observation_counts[large_index] == [0, 0, 0]

    policy.reset()
    assert policy._native_outstanding_counts == []
    policy._initialize_contextual_storage(servers[:2])
    assert policy._native_outstanding_counts == [0, 0]


@pytest.mark.parametrize(
    ("configs", "requests"),
    [
        (build_server_configs(), build_requests(90)),
        (build_stress_server_configs(10), build_requests(300)),
    ],
    ids=("small-heterogeneous", "larger-multiserver"),
)
def test_simulator_outputs_and_final_policy_state_match_between_backends(
    configs: list[object], requests: list[Request]
) -> None:
    """Compare complete deterministic simulation traces, metrics, and policy state."""
    python_policy = ContextualQueueAwareUCBPolicy(alpha=0.65, backend="python")
    native_policy = ContextualQueueAwareUCBPolicy(alpha=0.65, backend="native")
    python_metrics = MetricsCollector()
    native_metrics = MetricsCollector()
    python_simulator = Simulator(configs, python_policy, seed=91)
    native_simulator = Simulator(configs, native_policy, seed=91)

    python_outcomes = python_simulator.run(requests, metrics_collector=python_metrics)
    native_outcomes = native_simulator.run(requests, metrics_collector=native_metrics)

    assert native_outcomes == python_outcomes
    assert native_metrics.summary() == python_metrics.summary()
    assert [server.state for server in native_simulator.servers] == [
        server.state for server in python_simulator.servers
    ]
    assert native_policy.selection_counts == python_policy.selection_counts
    assert native_policy.observation_counts == python_policy.observation_counts
    assert native_policy.estimated_mean_service_times == python_policy.estimated_mean_service_times
    assert native_policy.pending_request_contexts == python_policy.pending_request_contexts


def test_all_twenty_canonical_contextual_trials_match_native_backend() -> None:
    """Keep a native-only canonical equivalence artifact out of canonical CSVs."""
    policy_names = (CONTEXTUAL_QUEUE_AWARE_UCB_NAME,)
    seeds = tuple(range(20))
    assert run_trials(
        policy_names=policy_names, seeds=seeds, contextual_backend="native"
    ) == run_trials(policy_names=policy_names, seeds=seeds, contextual_backend="python")


def test_native_benchmark_helpers_include_kernel_boundary_and_stress_parity() -> None:
    kernel_result = run_kernel_benchmark(
        server_counts=(3,), calls_per_measurement=10, repetitions=1
    )[0]
    boundary_result = run_native_boundary_benchmark(
        server_counts=(3,), calls_per_measurement=10, repetitions=1
    )[0]
    stress_result = run_native_stress_benchmark(
        request_count=12, trial_count=2, server_counts=(3,), repetitions=2
    )[0]

    assert kernel_result.server_count == 3
    assert kernel_result.python_seconds_per_selection > 0.0
    assert kernel_result.native_seconds_per_selection > 0.0
    assert boundary_result.full_native_policy_seconds_per_selection > 0.0
    assert boundary_result.reconstructed_inputs_seconds_per_selection > 0.0
    assert boundary_result.input_preparation_seconds_per_selection > 0.0
    assert boundary_result.raw_validating_native_seconds_per_selection > 0.0
    assert boundary_result.prepared_native_seconds_per_selection > 0.0
    assert boundary_result.post_call_bookkeeping_seconds_per_selection > 0.0
    assert stress_result.server_count == 3
    assert stress_result.python_min_elapsed_seconds > 0.0
    assert stress_result.native_min_elapsed_seconds > 0.0


def _process_pool_is_available() -> bool:
    """Avoid failing the native spawn test on restricted test environments."""
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")):
            pass
    except (NotImplementedError, OSError):
        return False
    return True


@pytest.mark.skipif(
    not _process_pool_is_available(),
    reason="the current environment does not permit ProcessPoolExecutor semaphores",
)
def test_native_extension_imports_in_spawned_workers_with_equal_results() -> None:
    tasks = build_stress_benchmark_trial_tasks(
        60, trial_count=2, server_count=10, contextual_backend="native"
    )
    assert execute_trial_tasks(tasks, workers=2) == execute_trial_tasks(tasks, workers=1)
