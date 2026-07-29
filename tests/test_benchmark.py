from __future__ import annotations

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from adaptive_resource_lab.benchmark import (
    BENCHMARK_PRESETS,
    BenchmarkConfigurationError,
    BenchmarkPreset,
    StressBenchmarkResult,
    build_benchmark_trial_tasks,
    build_stress_benchmark_trial_tasks,
    calculate_benchmark_result,
    calculate_stress_benchmark_result,
    get_benchmark_preset,
    run_benchmark,
    validate_benchmark_preset,
    write_benchmark_results,
    write_stress_benchmark_results,
)
from adaptive_resource_lab.heterogeneous import (
    DEFAULT_WORKLOAD_SEED,
    build_requests,
)
from adaptive_resource_lab.models import WorkloadClass
from adaptive_resource_lab.runner import execute_trial_tasks


def _process_pool_is_available() -> bool:
    """Return whether this environment permits ProcessPoolExecutor resources."""
    try:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn")
        ):
            pass
    except (NotImplementedError, OSError):
        return False
    return True


requires_process_pool = pytest.mark.skipif(
    not _process_pool_is_available(),
    reason="the current environment does not permit ProcessPoolExecutor semaphores",
)


def test_named_presets_have_fixed_balanced_scales_and_valid_workers() -> None:
    assert set(BENCHMARK_PRESETS) == {"quick", "full", "stress"}

    quick = get_benchmark_preset("quick")
    full = get_benchmark_preset("full")
    stress = get_benchmark_preset("stress")

    assert quick.request_counts == (600, 6_000)
    assert quick.trial_count == 8
    assert quick.worker_counts == (1, 2, 4)
    assert quick.repetitions == 1
    assert full.request_counts == (600, 6_000, 60_000)
    assert full.trial_count == 20
    assert full.worker_counts == (1, 2, 4)
    assert full.repetitions == 3
    assert stress.request_counts == (6_000, 60_000)
    assert stress.trial_count == 10
    assert stress.worker_counts == (1,)
    assert stress.repetitions == 3
    assert stress.server_counts == (3, 10, 30, 100)
    assert quick.server_counts == full.server_counts == (3,)
    for preset in (quick, full, stress):
        assert all(request_count > 0 and request_count % 3 == 0 for request_count in preset.request_counts)
        assert all(worker_count > 0 for worker_count in preset.worker_counts)
        assert all(server_count > 0 for server_count in preset.server_counts)
        assert preset.trial_count > 0


def test_unknown_and_invalid_presets_are_rejected() -> None:
    with pytest.raises(BenchmarkConfigurationError, match="Unknown benchmark preset"):
        get_benchmark_preset("not-a-preset")

    with pytest.raises(BenchmarkConfigurationError, match="divisible by three"):
        validate_benchmark_preset(
            BenchmarkPreset("bad", (601,), 1, (1,), 1)
        )
    with pytest.raises(BenchmarkConfigurationError, match="begin with"):
        validate_benchmark_preset(
            BenchmarkPreset("bad", (600,), 1, (2,), 1)
        )
    with pytest.raises(BenchmarkConfigurationError, match="trial count"):
        validate_benchmark_preset(
            BenchmarkPreset("bad", (600,), 0, (1,), 1)
        )
    with pytest.raises(BenchmarkConfigurationError, match="server counts"):
        validate_benchmark_preset(
            BenchmarkPreset("bad", (600,), 1, (1,), 1, (3, 3))
        )
    with pytest.raises(BenchmarkConfigurationError, match="begin with the 3-server"):
        validate_benchmark_preset(
            BenchmarkPreset("bad", (600,), 1, (1,), 1, (10, 30))
        )
    with pytest.raises(BenchmarkConfigurationError, match="only the serial"):
        validate_benchmark_preset(
            BenchmarkPreset("bad", (600,), 1, (1, 2), 1, (3, 10))
        )


def test_scaled_heterogeneous_workloads_stay_balanced_and_deterministic() -> None:
    canonical = build_requests()
    explicit_canonical = build_requests(600, workload_seed=DEFAULT_WORKLOAD_SEED)
    larger = build_requests(6_000, workload_seed=DEFAULT_WORKLOAD_SEED)

    assert canonical == explicit_canonical
    assert Counter(request.workload_class for request in canonical) == {
        WorkloadClass.SMALL: 200,
        WorkloadClass.MEDIUM: 200,
        WorkloadClass.LARGE: 200,
    }
    assert Counter(request.workload_class for request in larger) == {
        WorkloadClass.SMALL: 2_000,
        WorkloadClass.MEDIUM: 2_000,
        WorkloadClass.LARGE: 2_000,
    }
    assert [request.request_id for request in larger] == list(range(6_000))
    assert [request.arrival_time for request in larger] == [index * 0.4 for index in range(6_000)]
    assert larger == build_requests(6_000, workload_seed=DEFAULT_WORKLOAD_SEED)


def test_benchmark_calculations_use_minimum_elapsed_time_for_rate_metrics() -> None:
    serial = calculate_benchmark_result(
        request_count=100,
        trial_count=4,
        worker_count=1,
        elapsed_seconds=(20.0, 22.0),
        serial_min_elapsed_seconds=20.0,
    )
    parallel = calculate_benchmark_result(
        request_count=100,
        trial_count=4,
        worker_count=4,
        elapsed_seconds=(5.0, 6.0),
        serial_min_elapsed_seconds=20.0,
    )

    assert serial.total_requests_simulated == 400
    assert serial.mean_elapsed_seconds == 21.0
    assert serial.min_elapsed_seconds == 20.0
    assert serial.trials_per_second == 0.2
    assert serial.requests_per_second == 20.0
    assert serial.speedup == 1.0
    assert serial.parallel_efficiency == 1.0
    assert parallel.speedup == 4.0
    assert parallel.parallel_efficiency == 1.0
    assert parallel.trials_per_second == 0.8
    assert parallel.requests_per_second == 80.0


def test_stress_benchmark_calculations_use_minimum_elapsed_time_for_scaling_metrics() -> None:
    three_servers = calculate_stress_benchmark_result(
        server_count=3,
        request_count=100,
        trial_count=4,
        worker_count=1,
        elapsed_seconds=(20.0, 22.0),
        three_server_min_elapsed_seconds=20.0,
    )
    ten_servers = calculate_stress_benchmark_result(
        server_count=10,
        request_count=100,
        trial_count=4,
        worker_count=1,
        elapsed_seconds=(50.0, 60.0),
        three_server_min_elapsed_seconds=20.0,
    )

    assert three_servers.total_requests_simulated == 400
    assert three_servers.requests_per_second == 20.0
    assert three_servers.seconds_per_request == 0.05
    assert three_servers.server_context_statistic_cells == 9
    assert three_servers.slowdown == 1.0
    assert ten_servers.requests_per_second == 8.0
    assert ten_servers.seconds_per_request == 0.125
    assert ten_servers.server_context_statistic_cells == 30
    assert ten_servers.slowdown == 2.5


def test_benchmark_csv_writes_one_row_per_measurement(tmp_path: Path) -> None:
    result = calculate_benchmark_result(
        request_count=12,
        trial_count=2,
        worker_count=1,
        elapsed_seconds=(2.0,),
        serial_min_elapsed_seconds=2.0,
    )
    output_path = tmp_path / "benchmark_results.csv"

    write_benchmark_results((result,), output_path)

    with output_path.open(newline="", encoding="utf-8") as output_file:
        rows = list(csv.DictReader(output_file))
    assert len(rows) == 1
    assert rows[0]["request_count"] == "12"
    assert rows[0]["total_requests_simulated"] == "24"


def test_stress_benchmark_csv_writes_the_server_scaling_fields(tmp_path: Path) -> None:
    result = calculate_stress_benchmark_result(
        server_count=5,
        request_count=12,
        trial_count=2,
        worker_count=1,
        elapsed_seconds=(2.0,),
        three_server_min_elapsed_seconds=1.0,
    )
    output_path = tmp_path / "stress_results.csv"

    write_stress_benchmark_results((result,), output_path)

    with output_path.open(newline="", encoding="utf-8") as output_file:
        rows = list(csv.DictReader(output_file))
    assert len(rows) == 1
    assert rows[0]["server_count"] == "5"
    assert rows[0]["request_count"] == "12"
    assert rows[0]["server_context_statistic_cells"] == "15"


def test_tiny_stress_benchmark_runs_one_result_per_requested_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_preset = BenchmarkPreset(
        name="tiny-stress",
        request_counts=(12,),
        trial_count=2,
        worker_counts=(1,),
        repetitions=1,
        server_counts=(3, 5),
    )
    monkeypatch.setattr(
        "adaptive_resource_lab.benchmark.BENCHMARK_PRESETS", {"tiny-stress": tiny_preset}
    )

    tasks = build_stress_benchmark_trial_tasks(12, trial_count=2, server_count=5)
    results = run_benchmark(
        "tiny-stress", output_path=tmp_path / "stress_results.csv", print_output=False
    )

    assert len(tasks) == 2
    assert all(task.server_count == 5 for task in tasks)
    assert len(results) == 2
    assert all(isinstance(result, StressBenchmarkResult) for result in results)
    stress_results = [result for result in results if isinstance(result, StressBenchmarkResult)]
    assert [result.server_count for result in stress_results] == [3, 5]
    assert [result.request_count for result in stress_results] == [12, 12]
    assert all(result.min_elapsed_seconds > 0.0 for result in stress_results)
    assert all(result.total_requests_simulated == 24 for result in stress_results)
    assert (tmp_path / "stress_results.csv").is_file()


@requires_process_pool
def test_small_benchmark_uses_serial_and_parallel_execution_with_equal_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_preset = BenchmarkPreset(
        name="tiny",
        request_counts=(12,),
        trial_count=2,
        worker_counts=(1, 2),
        repetitions=1,
    )
    monkeypatch.setattr("adaptive_resource_lab.benchmark.BENCHMARK_PRESETS", {"tiny": tiny_preset})
    tasks = build_benchmark_trial_tasks(12, trial_count=2)

    serial_results = execute_trial_tasks(tasks, workers=1)
    parallel_results = execute_trial_tasks(tasks, workers=2)
    benchmark_results = run_benchmark(
        "tiny", output_path=tmp_path / "benchmark_results.csv", print_output=False
    )

    assert serial_results == parallel_results
    assert len(benchmark_results) == 2
    assert [result.worker_count for result in benchmark_results] == [1, 2]
    assert all(result.min_elapsed_seconds > 0.0 for result in benchmark_results)
    assert all(result.total_requests_simulated == 24 for result in benchmark_results)
