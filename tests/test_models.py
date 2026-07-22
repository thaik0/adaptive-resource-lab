from dataclasses import FrozenInstanceError

import pytest

from adaptive_resource_lab import (
    Request,
    RequestOutcome,
    ServerConfig,
    ServerState,
    ServiceTimeChange,
)


def test_request_construction_and_defaults() -> None:
    request = Request(request_id=1, arrival_time=0.0)

    assert request.request_id == 1
    assert request.arrival_time == 0.0
    assert request.size == 1.0
    assert request.priority == 0
    assert request.sla is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"request_id": -1, "arrival_time": 0.0}, "request_id"),
        ({"request_id": 1, "arrival_time": -0.1}, "arrival_time"),
        ({"request_id": 1, "arrival_time": 0.0, "size": 0.0}, "size"),
        ({"request_id": 1, "arrival_time": 0.0, "size": -1.0}, "size"),
        ({"request_id": 1, "arrival_time": 0.0, "priority": -1}, "priority"),
        ({"request_id": 1, "arrival_time": 0.0, "sla": 0.0}, "sla"),
        ({"request_id": 1, "arrival_time": 0.0, "sla": -1.0}, "sla"),
    ],
)
def test_request_validation(kwargs: dict[str, float | int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Request(**kwargs)


def test_server_config_construction_defaults_boundaries_and_immutability() -> None:
    config = ServerConfig(
        server_id=0,
        mean_service_time=2.5,
        cost_per_request=0.0,
        failure_probability=0.0,
    )
    certain_failure_config = ServerConfig(
        server_id=1,
        mean_service_time=1.0,
        cost_per_request=3.5,
        failure_probability=1.0,
        capacity=1,
    )

    assert config.capacity == 1
    assert config.failure_probability == 0.0
    assert certain_failure_config.failure_probability == 1.0
    assert certain_failure_config.capacity == 1
    with pytest.raises(FrozenInstanceError):
        config.capacity = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "server_id": -1,
                "mean_service_time": 1.0,
                "cost_per_request": 0.0,
                "failure_probability": 0.0,
            },
            "server_id",
        ),
        (
            {
                "server_id": 0,
                "mean_service_time": 0.0,
                "cost_per_request": 0.0,
                "failure_probability": 0.0,
            },
            "mean_service_time",
        ),
        (
            {
                "server_id": 0,
                "mean_service_time": -1.0,
                "cost_per_request": 0.0,
                "failure_probability": 0.0,
            },
            "mean_service_time",
        ),
        (
            {
                "server_id": 0,
                "mean_service_time": 1.0,
                "cost_per_request": -0.01,
                "failure_probability": 0.0,
            },
            "cost_per_request",
        ),
        (
            {
                "server_id": 0,
                "mean_service_time": 1.0,
                "cost_per_request": 0.0,
                "failure_probability": -0.01,
            },
            "failure_probability",
        ),
        (
            {
                "server_id": 0,
                "mean_service_time": 1.0,
                "cost_per_request": 0.0,
                "failure_probability": 1.01,
            },
            "failure_probability",
        ),
        (
            {
                "server_id": 0,
                "mean_service_time": 1.0,
                "cost_per_request": 0.0,
                "failure_probability": 0.0,
                "capacity": 0,
            },
            "capacity",
        ),
    ],
)
def test_server_config_validation(kwargs: dict[str, float | int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ServerConfig(**kwargs)


def test_service_time_change_construction_zero_time_and_immutability() -> None:
    change = ServiceTimeChange(time=0.0, server_id=2, new_mean_service_time=0.7)

    assert change == ServiceTimeChange(0.0, 2, 0.7)
    with pytest.raises(FrozenInstanceError):
        change.time = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"time": -0.1, "server_id": 0, "new_mean_service_time": 1.0}, "time"),
        ({"time": float("nan"), "server_id": 0, "new_mean_service_time": 1.0}, "time"),
        ({"time": float("inf"), "server_id": 0, "new_mean_service_time": 1.0}, "time"),
        ({"time": 0.0, "server_id": -1, "new_mean_service_time": 1.0}, "server_id"),
        (
            {"time": 0.0, "server_id": 0, "new_mean_service_time": 0.0},
            "new_mean_service_time",
        ),
        (
            {"time": 0.0, "server_id": 0, "new_mean_service_time": -1.0},
            "new_mean_service_time",
        ),
        (
            {"time": 0.0, "server_id": 0, "new_mean_service_time": float("nan")},
            "new_mean_service_time",
        ),
        (
            {"time": 0.0, "server_id": 0, "new_mean_service_time": float("inf")},
            "new_mean_service_time",
        ),
    ],
)
def test_service_time_change_validation(
    kwargs: dict[str, float | int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ServiceTimeChange(**kwargs)


def test_server_state_construction_defaults_and_total_requests_in_system() -> None:
    default_state = ServerState()
    state = ServerState(
        queued_requests=3,
        active_requests=2,
        completed_requests=7,
        failed_requests=1,
    )

    assert default_state == ServerState(0, 0, 0, 0)
    assert state.total_requests_in_system == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"queued_requests": -1},
        {"active_requests": -1},
        {"completed_requests": -1},
        {"failed_requests": -1},
    ],
)
def test_server_state_rejects_negative_counts(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="must be nonnegative"):
        ServerState(**kwargs)


def test_request_outcome_construction_and_latency_properties() -> None:
    outcome = RequestOutcome(
        request_id=0,
        server_id=0,
        start_time=0.0,
        completion_time=1.25,
        queue_delay=0.75,
        service_time=1.25,
        cost=0.0,
        succeeded=True,
    )

    assert outcome.processing_latency == pytest.approx(1.25)
    assert outcome.total_latency == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "request_id": -1,
                "server_id": 0,
                "start_time": 0.0,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": 1.0,
                "cost": 0.0,
                "succeeded": True,
            },
            "request_id",
        ),
        (
            {
                "request_id": 0,
                "server_id": -1,
                "start_time": 0.0,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": 1.0,
                "cost": 0.0,
                "succeeded": True,
            },
            "server_id",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": -0.1,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": 1.1,
                "cost": 0.0,
                "succeeded": True,
            },
            "start_time",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": 0.0,
                "completion_time": -0.1,
                "queue_delay": 0.0,
                "service_time": 0.0,
                "cost": 0.0,
                "succeeded": True,
            },
            "completion_time",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": 0.0,
                "completion_time": 1.0,
                "queue_delay": -0.1,
                "service_time": 1.0,
                "cost": 0.0,
                "succeeded": True,
            },
            "queue_delay",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": 0.0,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": -0.1,
                "cost": 0.0,
                "succeeded": True,
            },
            "service_time",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": 0.0,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": 1.0,
                "cost": -0.1,
                "succeeded": True,
            },
            "cost",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": 2.0,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": 0.0,
                "cost": 0.0,
                "succeeded": True,
            },
            "must not be earlier",
        ),
        (
            {
                "request_id": 0,
                "server_id": 0,
                "start_time": 0.0,
                "completion_time": 1.0,
                "queue_delay": 0.0,
                "service_time": 0.5,
                "cost": 0.0,
                "succeeded": False,
            },
            "must equal service_time",
        ),
    ],
)
def test_request_outcome_validation(
    kwargs: dict[str, float | int | bool], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RequestOutcome(**kwargs)
