from __future__ import annotations

from collections import Counter

import pytest

from adaptive_resource_lab.heterogeneous import (
    CONTEXTUAL_QUEUE_AWARE_UCB_NAME,
    DEFAULT_WORKLOAD_SEED,
    HETEROGENEOUS_POLICY_NAMES,
    SUMMARY_FIELDNAMES,
    TRIAL_FIELDNAMES,
    aggregate_trial_results,
    build_requests,
    build_server_configs,
    build_stress_server_configs,
    run_experiment,
    run_stress_trial,
    run_trial,
    run_trials,
)
from adaptive_resource_lab.models import WorkloadClass


def test_canonical_workload_is_balanced_shuffled_and_deterministic() -> None:
    first = build_requests()
    second = build_requests(workload_seed=DEFAULT_WORKLOAD_SEED)
    classes = [request.workload_class for request in first]

    assert len(first) == 600
    assert Counter(classes) == {
        WorkloadClass.SMALL: 200,
        WorkloadClass.MEDIUM: 200,
        WorkloadClass.LARGE: 200,
    }
    assert [request.request_id for request in first] == list(range(600))
    assert [request.arrival_time for request in first] == [index * 0.4 for index in range(600)]
    assert [request.workload_class for request in second] == classes
    assert classes != [
        (WorkloadClass.SMALL, WorkloadClass.MEDIUM, WorkloadClass.LARGE)[index % 3]
        for index in range(600)
    ]


def test_workload_seed_controls_only_class_order() -> None:
    default_classes = [request.workload_class for request in build_requests()]
    alternative_classes = [
        request.workload_class for request in build_requests(workload_seed=2027)
    ]

    assert alternative_classes != default_classes
    assert Counter(alternative_classes) == Counter(default_classes)


def test_heterogeneous_server_profiles_match_the_specialist_matrix() -> None:
    configs = build_server_configs()

    assert [config.server_id for config in configs] == [0, 1, 2]
    assert [
        (
            config.workload_service_profile.small,
            config.workload_service_profile.medium,
            config.workload_service_profile.large,
        )
        for config in configs
        if config.workload_service_profile is not None
    ] == [
        (0.45, 1.0, 2.2),
        (0.9, 0.65, 1.1),
        (1.6, 1.0, 0.55),
    ]


@pytest.mark.parametrize("server_count", (3, 10, 30))
def test_stress_server_pool_cycles_specialists_in_stable_unique_id_order(
    server_count: int,
) -> None:
    first = build_stress_server_configs(server_count)
    second = build_stress_server_configs(server_count)
    canonical = build_server_configs()

    assert first == second
    assert [config.server_id for config in first] == list(range(server_count))
    assert len({config.server_id for config in first}) == server_count
    assert first[:3] == canonical
    assert [
        config.workload_service_profile for config in first
    ] == [
        canonical[index % 3].workload_service_profile
        for index in range(server_count)
    ]
    assert [config.cost_per_request for config in first] == [
        canonical[index % 3].cost_per_request for index in range(server_count)
    ]
    assert [config.failure_probability for config in first] == [
        canonical[index % 3].failure_probability for index in range(server_count)
    ]


@pytest.mark.parametrize("server_count", (0, -1))
def test_stress_server_pool_rejects_nonpositive_counts(server_count: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        build_stress_server_configs(server_count)


def test_stress_trial_is_deterministic_and_routes_only_to_its_larger_pool() -> None:
    first = run_stress_trial(
        CONTEXTUAL_QUEUE_AWARE_UCB_NAME,
        seed=7,
        request_count=30,
        server_count=10,
    )
    second = run_stress_trial(
        CONTEXTUAL_QUEUE_AWARE_UCB_NAME,
        seed=7,
        request_count=30,
        server_count=10,
    )

    assert first == second
    assert first.server_ids == tuple(range(10))
    assert len(first.server_request_counts) == 10
    assert sum(first.server_request_counts) == 30


def test_reduced_trials_include_every_policy_and_complete_class_metrics() -> None:
    workload = build_requests(12)
    classes_before_trials = [request.workload_class for request in workload]
    trials = run_trials(seeds=(0, 1), requests=workload)

    assert len(trials) == len(HETEROGENEOUS_POLICY_NAMES) * 2
    assert {(result.policy, result.seed) for result in trials} == {
        (policy_name, seed)
        for policy_name in HETEROGENEOUS_POLICY_NAMES
        for seed in (0, 1)
    }
    assert [request.workload_class for request in workload] == classes_before_trials
    for result in trials:
        assert result.total_requests == 12
        assert (
            result.server_0_requests
            + result.server_1_requests
            + result.server_2_requests
        ) == 12
        assert all(
            getattr(result, f"{workload_name}_server_0_requests")
            + getattr(result, f"{workload_name}_server_1_requests")
            + getattr(result, f"{workload_name}_server_2_requests")
            == 4
            for workload_name in ("small", "medium", "large")
        )
        assert all(
            getattr(result, f"{workload_name}_{metric_name}") >= 0.0
            for workload_name in ("small", "medium", "large")
            for metric_name in ("mean_latency", "p95_latency", "mean_queue_delay")
        )

    summaries = aggregate_trial_results(trials)
    assert [summary.policy for summary in summaries] == list(HETEROGENEOUS_POLICY_NAMES)
    assert all(
        f"{workload_name}_mean_latency" in summary.metrics
        for summary in summaries
        for workload_name in ("small", "medium", "large")
    )


def test_simulator_seed_does_not_change_the_supplied_workload_order() -> None:
    workload = build_requests(12)
    before = tuple(request.workload_class for request in workload)

    run_trial("Random", seed=0, requests=workload)
    run_trial("Random", seed=19, requests=workload)

    assert tuple(request.workload_class for request in workload) == before


def test_heterogeneous_experiment_writes_deterministic_csvs_and_required_plots(
    tmp_path,
) -> None:
    first_output_dir = tmp_path / "first"
    second_output_dir = tmp_path / "second"
    first = run_experiment(first_output_dir, request_count=12, seeds=(0, 1))
    second = run_experiment(second_output_dir, request_count=12, seeds=(0, 1))

    assert len(first.trials) == len(HETEROGENEOUS_POLICY_NAMES) * 2
    assert first == second
    assert (first_output_dir / "trial_metrics.csv").read_text() == (
        second_output_dir / "trial_metrics.csv"
    ).read_text()
    assert (first_output_dir / "summary_metrics.csv").read_text() == (
        second_output_dir / "summary_metrics.csv"
    ).read_text()
    assert (first_output_dir / "trial_metrics.csv").read_text().splitlines()[0].split(
        ","
    ) == list(TRIAL_FIELDNAMES)
    assert (first_output_dir / "summary_metrics.csv").read_text().splitlines()[0].split(
        ","
    ) == list(SUMMARY_FIELDNAMES)
    for filename in (
        "overall_mean_latency.png",
        "latency_by_workload.png",
        "routing_by_workload.png",
    ):
        output_path = first_output_dir / filename
        assert output_path.is_file()
        assert output_path.stat().st_size > 0


def test_heterogeneous_policy_set_adds_contextual_queue_aware_ucb_only_here() -> None:
    assert HETEROGENEOUS_POLICY_NAMES[-1] == CONTEXTUAL_QUEUE_AWARE_UCB_NAME
    assert HETEROGENEOUS_POLICY_NAMES.count(CONTEXTUAL_QUEUE_AWARE_UCB_NAME) == 1


@pytest.mark.parametrize("request_count", (0, 2, 4, 601))
def test_workload_builder_requires_an_even_three_class_split(request_count: int) -> None:
    with pytest.raises(ValueError):
        build_requests(request_count)
