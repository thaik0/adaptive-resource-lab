import random

import pytest

from adaptive_resource_lab import (
    Request,
    Server,
    ServerConfig,
    WorkloadClass,
    WorkloadServiceProfile,
)


def make_server(*, failure_probability: float = 0.0) -> Server:
    return Server(
        ServerConfig(
            server_id=4,
            mean_service_time=2.0,
            cost_per_request=1.25,
            failure_probability=failure_probability,
        )
    )


class FixedServiceRng:
    """Small RNG stand-in that makes queue-state timing easy to inspect."""

    def __init__(self, service_times: list[float]) -> None:
        self._service_times = iter(service_times)

    def expovariate(self, rate: float) -> float:
        return next(self._service_times)

    def random(self) -> float:
        return 0.5


class RateRecordingRng(FixedServiceRng):
    """Record the rates passed to exponential service-time sampling."""

    def __init__(self, service_times: list[float]) -> None:
        super().__init__(service_times)
        self.rates: list[float] = []

    def expovariate(self, rate: float) -> float:
        self.rates.append(rate)
        return super().expovariate(rate)


def test_new_server_has_no_active_or_queued_requests() -> None:
    server = make_server()

    assert server.state.active_requests == 0
    assert server.state.queued_requests == 0
    assert server.state.total_requests_in_system == 0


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
    assert server.state.active_requests == 1
    assert server.state.queued_requests == 0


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
    assert server.state.active_requests == 1
    assert server.state.queued_requests == 1


def test_request_size_scales_the_service_time_mean() -> None:
    small_outcome = make_server().process(
        Request(request_id=1, arrival_time=0.0, size=1.0), random.Random(13)
    )
    large_outcome = make_server().process(
        Request(request_id=2, arrival_time=0.0, size=2.0), random.Random(13)
    )

    assert large_outcome.service_time == pytest.approx(small_outcome.service_time * 2)


def test_profile_free_server_uses_its_existing_service_time_mean() -> None:
    server = make_server()
    rng = RateRecordingRng([1.0])

    server.process(Request(request_id=0, arrival_time=0.0), rng)  # type: ignore[arg-type]

    assert rng.rates == [0.5]


def test_workload_profile_selects_the_hidden_mean_for_each_request_class() -> None:
    profile = WorkloadServiceProfile(small=0.5, medium=1.0, large=2.0)
    server = Server(
        ServerConfig(
            server_id=4,
            mean_service_time=9.0,
            cost_per_request=1.25,
            failure_probability=0.0,
            workload_service_profile=profile,
        )
    )
    rng = RateRecordingRng([1.0, 1.0, 1.0])

    for request_id, workload_class in enumerate(WorkloadClass):
        server.process(
            Request(
                request_id=request_id,
                arrival_time=float(request_id),
                workload_class=workload_class,
            ),
            rng,  # type: ignore[arg-type]
        )

    assert rng.rates == [2.0, 1.0, 0.5]
    assert not hasattr(server.state, "workload_service_profile")


def test_workload_profile_still_respects_request_size_and_survives_reset() -> None:
    profile = WorkloadServiceProfile(small=0.5, medium=1.0, large=2.0)
    server = Server(
        ServerConfig(
            server_id=4,
            mean_service_time=9.0,
            cost_per_request=1.25,
            failure_probability=0.0,
            workload_service_profile=profile,
        )
    )
    first_rng = RateRecordingRng([1.0])
    first = server.process(
        Request(
            request_id=0,
            arrival_time=0.0,
            size=2.0,
            workload_class=WorkloadClass.SMALL,
        ),
        first_rng,  # type: ignore[arg-type]
    )
    server.reset()
    second_rng = RateRecordingRng([1.0])
    second = server.process(
        Request(
            request_id=0,
            arrival_time=0.0,
            size=2.0,
            workload_class=WorkloadClass.SMALL,
        ),
        second_rng,  # type: ignore[arg-type]
    )

    assert first_rng.rates == [1.0]
    assert second_rng.rates == [1.0]
    assert first == second
    assert server.config.workload_service_profile is profile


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
    assert successful_server.state.active_requests == 1
    assert failed_server.state.queued_requests == 0
    assert failed_server.state.active_requests == 1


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


def test_several_overlapping_requests_increment_the_queued_count() -> None:
    server = make_server()
    rng = FixedServiceRng([4.0, 3.0, 2.0, 1.0])

    for request_id in range(4):
        server.process(Request(request_id=request_id, arrival_time=0.0), rng)  # type: ignore[arg-type]

    assert server.state.active_requests == 1
    assert server.state.queued_requests == 3
    assert server.state.total_requests_in_system == 4


def test_refresh_state_tracks_completion_boundaries_and_promotes_queued_work() -> None:
    server = make_server()
    rng = FixedServiceRng([2.0, 3.0, 4.0])
    server.process(Request(request_id=1, arrival_time=0.0), rng)  # type: ignore[arg-type]
    server.process(Request(request_id=2, arrival_time=0.5), rng)  # type: ignore[arg-type]
    server.process(Request(request_id=3, arrival_time=1.0), rng)  # type: ignore[arg-type]
    next_available_time = server.next_available_time

    server.refresh_state(1.5)
    assert (server.state.active_requests, server.state.queued_requests) == (1, 2)

    server.refresh_state(2.0)
    assert (server.state.active_requests, server.state.queued_requests) == (1, 1)

    server.refresh_state(9.0)
    assert (server.state.active_requests, server.state.queued_requests) == (0, 0)
    assert server.state.completed_requests == 3
    assert server.state.failed_requests == 0
    assert server.next_available_time == next_available_time


@pytest.mark.parametrize("current_time", (-0.1, float("nan"), float("inf")))
def test_refresh_state_rejects_invalid_times(current_time: float) -> None:
    with pytest.raises(ValueError, match="current_time"):
        make_server().refresh_state(current_time)


def test_complete_one_updates_only_visible_load() -> None:
    server = make_server()
    rng = FixedServiceRng([2.0, 3.0])
    first = server.process(Request(request_id=1, arrival_time=0.0), rng)  # type: ignore[arg-type]
    second = server.process(Request(request_id=2, arrival_time=0.0), rng)  # type: ignore[arg-type]
    next_available_time = server.next_available_time

    server.complete_one()

    assert (server.state.active_requests, server.state.queued_requests) == (1, 0)
    assert (server.state.completed_requests, server.state.failed_requests) == (2, 0)
    assert server.next_available_time == second.completion_time == next_available_time

    server.complete_one()

    assert server.state.total_requests_in_system == 0
    assert first.completion_time < second.completion_time
    with pytest.raises(RuntimeError, match="no pending completion"):
        server.complete_one()


def test_queue_tracking_preserves_existing_outcome_calculations() -> None:
    server = make_server()
    expected_rng = random.Random(18)
    first_service_time = expected_rng.expovariate(1 / 2.0)
    expected_rng.random()
    second_service_time = expected_rng.expovariate(1 / 2.0)
    expected_rng.random()
    actual_rng = random.Random(18)

    first = server.process(Request(request_id=1, arrival_time=0.0), actual_rng)
    second = server.process(Request(request_id=2, arrival_time=0.1), actual_rng)

    assert first.service_time == pytest.approx(first_service_time)
    assert second.start_time == pytest.approx(first_service_time)
    assert second.queue_delay == pytest.approx(first_service_time - 0.1)
    assert second.service_time == pytest.approx(second_service_time)
    assert second.completion_time == pytest.approx(
        first_service_time + second_service_time
    )


def test_queue_tracking_preserves_seeded_determinism_for_multiple_requests() -> None:
    requests = [
        Request(request_id=1, arrival_time=0.0),
        Request(request_id=2, arrival_time=0.25),
        Request(request_id=3, arrival_time=0.5),
    ]
    first_server = make_server()
    second_server = make_server()
    first_rng = random.Random(19)
    second_rng = random.Random(19)

    first = [first_server.process(request, first_rng) for request in requests]
    second = [second_server.process(request, second_rng) for request in requests]

    assert first == second
    assert first_server.state == second_server.state


def test_server_reset_clears_outstanding_queue_state() -> None:
    server = make_server()
    server.process(
        Request(request_id=1, arrival_time=0.0), FixedServiceRng([5.0])  # type: ignore[arg-type]
    )

    server.reset()

    assert server.next_available_time == 0.0
    assert server.state.active_requests == 0
    assert server.state.queued_requests == 0


@pytest.mark.parametrize("new_mean", (0.0, -1.0, float("nan"), float("inf")))
def test_service_time_changes_reject_nonpositive_or_nonfinite_means(
    new_mean: float,
) -> None:
    with pytest.raises(ValueError, match="new_mean_service_time"):
        make_server().apply_service_time_change(new_mean)


def test_service_time_change_only_affects_future_sampling_and_not_configuration() -> None:
    server = make_server()
    rng = RateRecordingRng([2.5, 7.5])
    first = server.process(Request(request_id=0, arrival_time=0.0), rng)  # type: ignore[arg-type]
    counters_before_change = (
        server.state.completed_requests,
        server.state.failed_requests,
    )
    next_available_before_change = server.next_available_time

    server.apply_service_time_change(4.0)
    second = server.process(Request(request_id=1, arrival_time=0.0), rng)  # type: ignore[arg-type]

    assert rng.rates == [0.5, 0.25]
    assert first.completion_time == 2.5
    assert next_available_before_change == first.completion_time
    assert server.config.mean_service_time == 2.0
    assert counters_before_change == (1, 0)
    assert server.state.completed_requests == 2
    assert server.state.failed_requests == 0
    assert second.start_time == first.completion_time


def test_service_time_change_does_not_clear_existing_queue_state_or_counters() -> None:
    server = make_server()
    server.process(
        Request(request_id=0, arrival_time=0.0), FixedServiceRng([5.0])  # type: ignore[arg-type]
    )
    before = (
        server.state.active_requests,
        server.state.queued_requests,
        server.state.completed_requests,
        server.state.failed_requests,
        server.next_available_time,
    )

    server.apply_service_time_change(3.0)

    assert (
        server.state.active_requests,
        server.state.queued_requests,
        server.state.completed_requests,
        server.state.failed_requests,
        server.next_available_time,
    ) == before
    assert server.config.mean_service_time == 2.0


def test_server_reset_restores_configured_service_time_mean_and_determinism() -> None:
    server = make_server()
    server.apply_service_time_change(4.0)
    server.reset()

    assert server._current_mean_service_time == 2.0
    request = Request(request_id=0, arrival_time=0.0)
    first = server.process(request, random.Random(42))
    second_server = make_server()
    second = second_server.process(request, random.Random(42))
    assert first == second
