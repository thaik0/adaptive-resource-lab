from __future__ import annotations

import csv
from pathlib import Path

from adaptive_resource_lab.baseline import POLICY_NAMES, build_requests, run_trial as run_baseline_trial
from adaptive_resource_lab.regime_change import (
    REGIME_CHANGE_TIME,
    SUMMARY_FIELDNAMES,
    TRIAL_FIELDNAMES,
    aggregate_trial_results,
    build_service_time_changes,
    run_experiment,
    run_trials,
)


def test_canonical_service_time_changes_match_the_documented_scenario() -> None:
    changes = build_service_time_changes()

    assert [(change.time, change.server_id, change.new_mean_service_time) for change in changes] == [
        (REGIME_CHANGE_TIME, 0, 1.8),
        (REGIME_CHANGE_TIME, 1, 0.7),
    ]
    assert changes is not build_service_time_changes()
    assert changes[0] is not build_service_time_changes()[0]


def test_reduced_regime_trials_include_all_policies_and_both_phases() -> None:
    results = run_trials(seeds=(0, 1), requests=build_requests(260))

    assert len(results) == len(POLICY_NAMES) * 2
    assert {result.policy for result in results} == set(POLICY_NAMES)
    assert {result.seed for result in results} == {0, 1}
    for result in results:
        assert tuple(result.to_row()) == TRIAL_FIELDNAMES
        assert (
            result.pre_server_0_requests
            + result.pre_server_1_requests
            + result.pre_server_2_requests
            == 250
        )
        assert (
            result.post_server_0_requests
            + result.post_server_1_requests
            + result.post_server_2_requests
            == 10
        )


def test_canonical_experiments_contain_seven_policies_and_140_trials() -> None:
    assert "Sliding-Window UCB" in POLICY_NAMES
    assert "Queue-Aware UCB" in POLICY_NAMES
    assert len(POLICY_NAMES) == 7
    assert len(POLICY_NAMES) * 20 == 140


def test_boundary_arrival_is_classified_as_post_change() -> None:
    requests = build_requests(260)
    results = run_trials(policy_names=("Round Robin",), seeds=(3,), requests=requests)
    result = results[0]

    assert requests[250].arrival_time == REGIME_CHANGE_TIME
    assert (
        result.pre_server_0_requests
        + result.pre_server_1_requests
        + result.pre_server_2_requests
        == 250
    )
    assert (
        result.post_server_0_requests
        + result.post_server_1_requests
        + result.post_server_2_requests
        == 10
    )


def test_reduced_experiment_writes_stable_csvs_and_nonempty_plots(tmp_path: Path) -> None:
    output_dir = tmp_path / "regime_change"
    first = run_experiment(output_dir, request_count=260, seeds=(0, 1))
    trial_path = output_dir / "trial_metrics.csv"
    summary_path = output_dir / "summary_metrics.csv"
    first_trial_contents = trial_path.read_text(encoding="utf-8")
    first_summary_contents = summary_path.read_text(encoding="utf-8")

    with trial_path.open(newline="", encoding="utf-8") as trial_file:
        trial_rows = list(csv.DictReader(trial_file))
    with summary_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))

    assert len(first.trials) == len(POLICY_NAMES) * 2
    assert len(first.summaries) == len(POLICY_NAMES)
    assert tuple(trial_rows[0]) == TRIAL_FIELDNAMES
    assert tuple(summary_rows[0]) == SUMMARY_FIELDNAMES
    assert len(trial_rows) == len(POLICY_NAMES) * 2
    assert len(summary_rows) == len(POLICY_NAMES)
    for filename in (
        "overall_mean_latency.png",
        "post_change_mean_latency.png",
        "post_change_queue_delay.png",
        "server_usage_by_phase.png",
    ):
        output_path = output_dir / filename
        assert output_path.is_file()
        assert output_path.stat().st_size > 0

    second = run_experiment(output_dir, request_count=260, seeds=(0, 1))
    assert second == first
    assert trial_path.read_text(encoding="utf-8") == first_trial_contents
    assert summary_path.read_text(encoding="utf-8") == first_summary_contents


def test_nonstationary_runs_do_not_change_stationary_baseline_results() -> None:
    workload = build_requests(12)
    before = run_baseline_trial("Random", seed=7, requests=workload)

    aggregate_trial_results(run_trials(policy_names=("Random",), seeds=(7,), requests=build_requests(260)))
    after = run_baseline_trial("Random", seed=7, requests=workload)

    assert after == before
