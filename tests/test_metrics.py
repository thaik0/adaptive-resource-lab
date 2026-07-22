from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from adaptive_resource_lab import (
    MetricsCollector,
    Request,
    RequestOutcome,
    RoundRobinPolicy,
    ServerConfig,
    SimulationMetrics,
    Simulator,
)


def outcome(
    request_id: int,
    *,
    server_id: int = 0,
    queue_delay: float = 0.0,
    service_time: float = 1.0,
    cost: float = 0.0,
    succeeded: bool = True,
) -> RequestOutcome:
    """Build a small valid outcome with a known latency."""
    return RequestOutcome(
        request_id=request_id,
        server_id=server_id,
        start_time=0.0,
        completion_time=service_time,
        queue_delay=queue_delay,
        service_time=service_time,
        cost=cost,
        succeeded=succeeded,
    )


def test_single_successful_outcome_is_collected() -> None:
    collector = MetricsCollector()
    collector.record(outcome(1, server_id=4, queue_delay=2.0, service_time=3.0, cost=1.5))

    summary = collector.summary()

    assert summary.total_requests == 1
    assert summary.successful_requests == 1
    assert summary.failed_requests == 0
    assert summary.mean_total_latency == pytest.approx(5.0)
    assert summary.p95_total_latency == pytest.approx(5.0)
    assert summary.mean_queue_delay == pytest.approx(2.0)
    assert summary.mean_service_time == pytest.approx(3.0)
    assert summary.failure_rate == pytest.approx(0.0)
    assert summary.total_cost == pytest.approx(1.5)
    assert summary.mean_cost_per_request == pytest.approx(1.5)
    assert summary.server_request_counts == {4: 1}


def test_single_failed_outcome_is_collected() -> None:
    collector = MetricsCollector()
    collector.record(outcome(1, succeeded=False))

    summary = collector.summary()

    assert summary.successful_requests == 0
    assert summary.failed_requests == 1
    assert summary.failure_rate == pytest.approx(1.0)


def test_multiple_outcomes_calculate_averages_cost_and_server_usage() -> None:
    collector = MetricsCollector()
    collector.record_many(
        [
            outcome(1, server_id=2, queue_delay=1.0, service_time=2.0, cost=3.0),
            outcome(2, server_id=7, queue_delay=3.0, service_time=4.0, cost=0.0, succeeded=False),
            outcome(3, server_id=2, queue_delay=2.0, service_time=6.0, cost=6.0),
        ]
    )

    summary = collector.summary()

    assert summary.total_requests == 3
    assert summary.successful_requests == 2
    assert summary.failed_requests == 1
    assert summary.mean_total_latency == pytest.approx(6.0)
    assert summary.mean_queue_delay == pytest.approx(2.0)
    assert summary.mean_service_time == pytest.approx(4.0)
    assert summary.failure_rate == pytest.approx(1 / 3)
    assert summary.total_cost == pytest.approx(9.0)
    assert summary.mean_cost_per_request == pytest.approx(3.0)
    assert summary.server_request_counts == {2: 2, 7: 1}


def test_record_many_matches_repeated_record_and_accepts_a_generator() -> None:
    outcomes = [outcome(1, cost=1.0), outcome(2, service_time=2.0, cost=2.0)]
    repeated = MetricsCollector()
    for item in outcomes:
        repeated.record(item)

    from_generator = MetricsCollector()
    from_generator.record_many(item for item in outcomes)

    assert from_generator.summary() == repeated.summary()


def test_p95_uses_nearest_rank_for_one_hundred_latencies() -> None:
    collector = MetricsCollector()
    collector.record_many(
        outcome(index, service_time=float(index)) for index in range(1, 101)
    )

    assert collector.summary().p95_total_latency == pytest.approx(95.0)


@pytest.mark.parametrize(
    ("outcomes", "expected_failure_rate"),
    [
        ([outcome(1), outcome(2)], 0.0),
        ([outcome(1, succeeded=False), outcome(2, succeeded=False)], 1.0),
        ([outcome(1), outcome(2, succeeded=False)], 0.5),
    ],
)
def test_failure_rates_cover_no_all_and_some_failures(
    outcomes: list[RequestOutcome], expected_failure_rate: float
) -> None:
    collector = MetricsCollector()
    collector.record_many(outcomes)

    assert collector.summary().failure_rate == pytest.approx(expected_failure_rate)


def test_summary_server_counts_are_independent_of_later_collection() -> None:
    collector = MetricsCollector()
    collector.record(outcome(1, server_id=1))
    first_summary = collector.summary()

    collector.record(outcome(2, server_id=2))

    assert first_summary.server_request_counts == {1: 1}
    assert collector.summary().server_request_counts == {1: 1, 2: 1}


def test_empty_collector_and_reset_raise_until_reused() -> None:
    collector = MetricsCollector()
    with pytest.raises(ValueError, match="without recorded outcomes"):
        collector.summary()

    collector.record(outcome(1))
    collector.reset()
    with pytest.raises(ValueError, match="without recorded outcomes"):
        collector.summary()

    collector.record(outcome(2, service_time=4.0))
    assert collector.summary().total_requests == 1
    assert collector.summary().mean_service_time == pytest.approx(4.0)


def test_summary_is_stable_and_metrics_fields_cannot_be_reassigned() -> None:
    collector = MetricsCollector()
    collector.record(outcome(1))

    first_summary = collector.summary()
    assert collector.summary() == first_summary
    collector.record(outcome(2))
    assert collector.summary().total_requests == 2
    assert isinstance(first_summary, SimulationMetrics)
    with pytest.raises(FrozenInstanceError):
        first_summary.total_requests = 2  # type: ignore[misc]


def make_config(server_id: int) -> ServerConfig:
    return ServerConfig(
        server_id=server_id,
        mean_service_time=1.0,
        cost_per_request=0.5,
        failure_probability=0.25,
    )


def test_simulator_streams_all_outcomes_without_changing_behavior_or_order() -> None:
    requests = [
        Request(request_id=3, arrival_time=1.0),
        Request(request_id=1, arrival_time=0.0),
        Request(request_id=2, arrival_time=0.0),
    ]
    collector = MetricsCollector()
    with_metrics = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=8)
    without_metrics = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=8)

    collected_outcomes = with_metrics.run(requests, metrics_collector=collector)
    plain_outcomes = without_metrics.run(requests)
    direct_collector = MetricsCollector()
    direct_collector.record_many(plain_outcomes)

    assert collected_outcomes == plain_outcomes
    assert [item.request_id for item in collected_outcomes] == [1, 2, 3]
    assert collector.summary() == direct_collector.summary()


def test_simulator_does_not_reset_a_supplied_collector() -> None:
    collector = MetricsCollector()
    collector.record(outcome(99))
    simulator = Simulator([make_config(0)], RoundRobinPolicy(), seed=9)

    outcomes = simulator.run([Request(request_id=1, arrival_time=0.0)], collector)

    assert collector.summary().total_requests == len(outcomes) + 1
