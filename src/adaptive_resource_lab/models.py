"""Validated domain models shared across the simulator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isclose, isfinite


class WorkloadClass(Enum):
    """The three observable request classes used by the heterogeneous scenario."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


@dataclass
class Request:
    """Describes a request when it arrives at the system.

    ``arrival_time`` is when routing is considered, not when service begins.
    A queued request can therefore have a later outcome ``start_time``.
    """

    request_id: int
    arrival_time: float
    size: float = 1.0
    priority: int = 0
    sla: float | None = None
    workload_class: WorkloadClass = WorkloadClass.MEDIUM

    def __post_init__(self) -> None:
        if self.request_id < 0:
            raise ValueError("request_id must be nonnegative")
        if not isfinite(self.arrival_time) or self.arrival_time < 0:
            raise ValueError("arrival_time must be finite and nonnegative")
        if not isfinite(self.size) or self.size <= 0:
            raise ValueError("size must be finite and greater than zero")
        if self.priority < 0:
            raise ValueError("priority must be nonnegative")
        if self.sla is not None and (not isfinite(self.sla) or self.sla <= 0):
            raise ValueError("sla must be finite and greater than zero when provided")
        if not isinstance(self.workload_class, WorkloadClass):
            raise TypeError("workload_class must be a WorkloadClass")


@dataclass(frozen=True)
class WorkloadServiceProfile:
    """Immutable mean service times for the three supported workload classes."""

    small: float
    medium: float
    large: float

    def __post_init__(self) -> None:
        for field_name, value in (
            ("small", self.small),
            ("medium", self.medium),
            ("large", self.large),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(
                    f"{field_name} must be finite and greater than zero"
                )

    def mean_for(self, workload_class: WorkloadClass) -> float:
        """Return this server's mean service time for ``workload_class``."""
        if workload_class is WorkloadClass.SMALL:
            return self.small
        if workload_class is WorkloadClass.MEDIUM:
            return self.medium
        if workload_class is WorkloadClass.LARGE:
            return self.large
        raise TypeError("workload_class must be a WorkloadClass")


@dataclass(frozen=True)
class ServerConfig:
    """Defines the fixed, immutable configuration of a server."""

    server_id: int
    mean_service_time: float
    cost_per_request: float
    failure_probability: float
    capacity: int = 1
    workload_service_profile: WorkloadServiceProfile | None = None

    def __post_init__(self) -> None:
        if self.server_id < 0:
            raise ValueError("server_id must be nonnegative")
        if not isfinite(self.mean_service_time) or self.mean_service_time <= 0:
            raise ValueError(
                "mean_service_time must be finite and greater than zero"
            )
        if not isfinite(self.cost_per_request) or self.cost_per_request < 0:
            raise ValueError("cost_per_request must be finite and nonnegative")
        if (
            not isfinite(self.failure_probability)
            or not 0 <= self.failure_probability <= 1
        ):
            raise ValueError(
                "failure_probability must be finite and between zero and one inclusive"
            )
        if self.capacity < 1:
            raise ValueError("capacity must be at least one")
        if (
            self.workload_service_profile is not None
            and not isinstance(self.workload_service_profile, WorkloadServiceProfile)
        ):
            raise TypeError(
                "workload_service_profile must be a WorkloadServiceProfile or None"
            )


@dataclass(frozen=True)
class ServiceTimeChange:
    """One deterministic change to a server's hidden service-time mean.

    The change affects service-time samples for assignments made at or after
    ``time``. Work already assigned keeps its originally sampled duration.
    """

    time: float
    server_id: int
    new_mean_service_time: float

    def __post_init__(self) -> None:
        if not isfinite(self.time) or self.time < 0:
            raise ValueError("time must be finite and nonnegative")
        if self.server_id < 0:
            raise ValueError("server_id must be nonnegative")
        if (
            not isfinite(self.new_mean_service_time)
            or self.new_mean_service_time <= 0
        ):
            raise ValueError(
                "new_mean_service_time must be finite and greater than zero"
            )


@dataclass
class ServerState:
    """Tracks policy-visible request counters for one server.

    Active and queued counts describe unfinished work at the latest completion
    advance; they do not reveal service-time parameters or future samples.
    """

    queued_requests: int = 0
    active_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0

    def __post_init__(self) -> None:
        if self.queued_requests < 0:
            raise ValueError("queued_requests must be nonnegative")
        if self.active_requests < 0:
            raise ValueError("active_requests must be nonnegative")
        if self.completed_requests < 0:
            raise ValueError("completed_requests must be nonnegative")
        if self.failed_requests < 0:
            raise ValueError("failed_requests must be nonnegative")

    @property
    def total_requests_in_system(self) -> int:
        """Return the number of queued and actively processing requests."""
        return self.queued_requests + self.active_requests


@dataclass
class RequestOutcome:
    """Records a request's assignment and eventual completion details.

    ``start_time`` is when service actually begins after waiting in the queue.
    ``completion_time`` is when delayed policy feedback becomes available.
    """

    request_id: int
    server_id: int
    start_time: float
    completion_time: float
    queue_delay: float
    service_time: float
    cost: float
    succeeded: bool

    def __post_init__(self) -> None:
        if self.request_id < 0:
            raise ValueError("request_id must be nonnegative")
        if self.server_id < 0:
            raise ValueError("server_id must be nonnegative")
        if not isfinite(self.start_time) or self.start_time < 0:
            raise ValueError("start_time must be finite and nonnegative")
        if not isfinite(self.completion_time) or self.completion_time < 0:
            raise ValueError("completion_time must be finite and nonnegative")
        if not isfinite(self.queue_delay) or self.queue_delay < 0:
            raise ValueError("queue_delay must be finite and nonnegative")
        if not isfinite(self.service_time) or self.service_time < 0:
            raise ValueError("service_time must be finite and nonnegative")
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError("cost must be finite and nonnegative")
        if self.completion_time < self.start_time:
            raise ValueError("completion_time must not be earlier than start_time")
        if not isclose(
            self.completion_time - self.start_time,
            self.service_time,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "completion_time - start_time must equal service_time within tolerance"
            )

    @property
    def processing_latency(self) -> float:
        """Return elapsed processing time, excluding queue delay."""
        return self.completion_time - self.start_time

    @property
    def total_latency(self) -> float:
        """Return queue delay plus service time."""
        return self.queue_delay + self.service_time
