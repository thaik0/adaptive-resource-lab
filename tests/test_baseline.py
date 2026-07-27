from __future__ import annotations

import copy
import csv
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from adaptive_resource_lab.baseline import (
    ARRIVAL_INTERVAL,
    DEFAULT_REQUEST_COUNT,
    POLICY_NAMES,
    TRIAL_FIELDNAMES,
    TrialResult,
    aggregate_trial_results,
    build_requests,
    build_server_configs,
    run_trial,
    run_trials,
    write_summary_metrics_csv,
    write_trial_metrics_csv,
)
from adaptive_resource_lab.plotting import create_baseline_plots


def make_trial(
    policy: str,
    *,
    mean_latency: float,
    server_0_requests: int,
    trial: int = 0,
) -> TrialResult:
    """Create a compact, valid trial record for aggregation tests."""
    return TrialResult(
        policy=policy,
        trial=trial,
        seed=trial,
        total_requests=10,
        successful_requests=9,
        failed_requests=1,
        mean_total_latency=mean_latency,
        p95_total_latency=mean_latency + 1.0,
        mean_queue_delay=mean_latency / 2,
        mean_service_time=mean_latency / 2,
        failure_rate=0.1,
        total_cost=2.0,
        mean_cost_per_request=0.2,
        server_0_requests=server_0_requests,
        server_1_requests=10 - server_0_requests,
        server_2_requests=0,
    )


def test_canonical_scenario_servers_and_workload_match_documentation() -> None:
    configs = build_server_configs()
    requests = build_requests()

    assert len(configs) == 3
    assert [
        (
            config.server_id,
            config.mean_service_time,
            config.cost_per_request,
            config.failure_probability,
            config.capacity,
        )
        for config in configs
    ] == [
        (0, 0.8, 0.05, 0.01, 1),
        (1, 1.2, 0.025, 0.02, 1),
        (2, 1.8, 0.01, 0.03, 1),
    ]
    assert len(requests) == DEFAULT_REQUEST_COUNT
    assert len({request.request_id for request in requests}) == DEFAULT_REQUEST_COUNT
    assert [request.arrival_time for request in requests] == sorted(
        request.arrival_time for request in requests
    )
    assert requests[0].arrival_time == 0.0
    assert requests[-1].arrival_time == pytest.approx(
        (DEFAULT_REQUEST_COUNT - 1) * ARRIVAL_INTERVAL
    )


def test_reduced_trials_have_complete_metrics_and_fresh_policy_state() -> None:
    workload = build_requests(12)
    results = run_trials(seeds=(3, 4), requests=workload)

    assert len(results) == len(POLICY_NAMES) * 2
    assert {result.policy for result in results} == set(POLICY_NAMES)
    for result in results:
        assert tuple(result.to_row()) == TRIAL_FIELDNAMES
        assert result.total_requests == len(workload)
        assert (
            result.server_0_requests
            + result.server_1_requests
            + result.server_2_requests
            == result.total_requests
        )

    after_random = run_trials(
        policy_names=("Random", "Round Robin"), seeds=(8,), requests=workload
    )[1]
    fresh_round_robin = run_trial("Round Robin", 8, requests=workload)
    assert after_random == fresh_round_robin


def test_trial_seed_determinism_and_human_readable_policy_names() -> None:
    workload = build_requests(10)

    assert run_trial("Least Loaded", 9, requests=workload) == run_trial(
        "Least Loaded", 9, requests=workload
    )
    assert POLICY_NAMES == (
        "Random",
        "Round Robin",
        "Least Loaded",
        "Epsilon Greedy",
        "UCB",
        "Queue-Aware UCB",
        "Sliding-Window UCB",
    )
    assert len(POLICY_NAMES) * 20 == 140


def test_aggregation_uses_means_sample_standard_deviations_and_server_usage() -> None:
    summaries = aggregate_trial_results(
        [
            make_trial("Random", mean_latency=1.0, server_0_requests=2),
            make_trial("Random", mean_latency=3.0, server_0_requests=6, trial=1),
            make_trial("Round Robin", mean_latency=10.0, server_0_requests=4),
        ]
    )
    random_summary, round_robin_summary = summaries

    assert random_summary.policy == "Random"
    assert random_summary.metrics["mean_total_latency"].mean == pytest.approx(2.0)
    assert random_summary.metrics["mean_total_latency"].std == pytest.approx(2**0.5)
    assert random_summary.metrics["server_0_requests"].mean == pytest.approx(4.0)
    assert random_summary.metrics["server_1_requests"].mean == pytest.approx(6.0)
    assert round_robin_summary.metrics["mean_total_latency"].mean == pytest.approx(10.0)
    assert round_robin_summary.metrics["mean_total_latency"].std == pytest.approx(0.0)
    assert round_robin_summary.metrics["server_0_requests"].mean == pytest.approx(4.0)


def test_csv_writers_create_stable_trial_and_summary_files(tmp_path: Path) -> None:
    workload = build_requests(8)
    first_trials = run_trials(seeds=(0, 1), requests=workload)
    first_summaries = aggregate_trial_results(first_trials)
    trial_path = tmp_path / "trial_metrics.csv"
    summary_path = tmp_path / "summary_metrics.csv"

    write_trial_metrics_csv(first_trials, trial_path)
    write_summary_metrics_csv(first_summaries, summary_path)

    with trial_path.open(newline="", encoding="utf-8") as trial_file:
        trial_rows = list(csv.DictReader(trial_file))
    with summary_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))
    assert trial_path.exists()
    assert summary_path.exists()
    assert tuple(trial_rows[0]) == TRIAL_FIELDNAMES
    assert "mean_total_latency_mean" in summary_rows[0]
    assert "server_2_requests_std" in summary_rows[0]
    assert len(trial_rows) == len(POLICY_NAMES) * 2
    assert len(summary_rows) == len(POLICY_NAMES)

    first_trial_contents = trial_path.read_text(encoding="utf-8")
    first_summary_contents = summary_path.read_text(encoding="utf-8")
    second_trials = run_trials(seeds=(0, 1), requests=workload)
    second_summaries = aggregate_trial_results(second_trials)
    write_trial_metrics_csv(second_trials, trial_path)
    write_summary_metrics_csv(second_summaries, summary_path)
    assert trial_path.read_text(encoding="utf-8") == first_trial_contents
    assert summary_path.read_text(encoding="utf-8") == first_summary_contents


def test_all_plots_are_created_and_do_not_mutate_aggregate_data(tmp_path: Path) -> None:
    summaries = aggregate_trial_results(
        run_trials(seeds=(0, 1), requests=build_requests(8))
    )
    before = copy.deepcopy(summaries)

    create_baseline_plots(summaries, tmp_path)

    assert summaries == before
    for filename in (
        "mean_latency.png",
        "p95_latency.png",
        "mean_queue_delay.png",
        "mean_cost.png",
        "server_usage.png",
    ):
        output_path = tmp_path / filename
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
