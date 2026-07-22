import random

import pytest

from adaptive_resource_lab import Request, Server, ServerConfig


def make_server(*, failure_probability: float = 0.0) -> Server:
    return Server(
        ServerConfig(
            server_id=4,
            mean_service_time=2.0,
            cost_per_request=1.25,
            failure_probability=failure_probability,
        )
    )


def test_idle_server_starts_immediately_and_updates_completion_time() -> None:
    server = make_server()
    expected_rng = random.Random(11)
    expected_service_time = expected_rng.expovariate(1 / 2.0)
    expected_rng.random()

    outcome = server.process(
        Request(request_id=1, arrival_time=3.0), random.Random(11)
    )

    assert outcome.start_time == 3.0
    assert outcome.queue_delay == 0.0
    assert outcome.service_time == pytest.approx(expected_service_time)
    assert outcome.completion_time == pytest.approx(3.0 + expected_service_time)
    assert server.next_available_time == pytest.approx(outcome.completion_time)
    assert outcome.cost == 1.25


def test_busy_server_makes_request_wait_for_its_completion() -> None:
    server = make_server()
    rng = random.Random(12)
    first = server.process(Request(request_id=1, arrival_time=0.0), rng)
    second = server.process(Request(request_id=2, arrival_time=0.5), rng)

    assert second.start_time == pytest.approx(first.completion_time)
    assert second.queue_delay == pytest.approx(first.completion_time - 0.5)
    assert second.completion_time == pytest.approx(
        second.start_time + second.service_time
    )
    assert server.next_available_time == pytest.approx(second.completion_time)


def test_request_size_scales_the_service_time_mean() -> None:
    small_outcome = make_server().process(
        Request(request_id=1, arrival_time=0.0, size=1.0), random.Random(13)
    )
    large_outcome = make_server().process(
        Request(request_id=2, arrival_time=0.0, size=2.0), random.Random(13)
    )

    assert large_outcome.service_time == pytest.approx(small_outcome.service_time * 2)


def test_success_and_failure_update_their_respective_counters() -> None:
    successful_server = make_server(failure_probability=0.0)
    failed_server = make_server(failure_probability=1.0)

    successful_outcome = successful_server.process(
        Request(request_id=1, arrival_time=0.0), random.Random(14)
    )
    failed_outcome = failed_server.process(
        Request(request_id=2, arrival_time=0.0), random.Random(14)
    )

    assert successful_outcome.succeeded is True
    assert successful_server.state.completed_requests == 1
    assert successful_server.state.failed_requests == 0
    assert failed_outcome.succeeded is False
    assert failed_server.state.completed_requests == 0
    assert failed_server.state.failed_requests == 1
    assert successful_server.state.queued_requests == 0
    assert successful_server.state.active_requests == 0
    assert failed_server.state.queued_requests == 0
    assert failed_server.state.active_requests == 0


def test_capacity_greater_than_one_is_rejected() -> None:
    config = ServerConfig(
        server_id=0,
        mean_service_time=1.0,
        cost_per_request=0.0,
        failure_probability=0.0,
        capacity=2,
    )

    with pytest.raises(ValueError, match="capacity == 1"):
        Server(config)


def test_the_same_rng_seed_produces_the_same_outcome() -> None:
    request = Request(request_id=1, arrival_time=2.0, size=1.5)

    first = make_server().process(request, random.Random(15))
    second = make_server().process(request, random.Random(15))

    assert first == second
