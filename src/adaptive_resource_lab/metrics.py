"""Streaming collection and summary of simulator request outcomes.

The p95 latency uses the nearest-rank method: for ``n`` sorted observations,
the selected rank is ``ceil(0.95 * n)`` (using one-based ranks).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil

from .models import RequestOutcome


@dataclass(frozen=True)
class SimulationMetrics:
    """An immutable aggregate summary of recorded request outcomes."""

    total_requests: int
    successful_requests: int
    failed_requests: int

    mean_total_latency: float
    p95_total_latency: float
    mean_queue_delay: float
    mean_service_time: float

    failure_rate: float

    total_cost: float
    mean_cost_per_request: float

    server_request_counts: dict[int, int]


class MetricsCollector:
    """Incrementally summarize outcomes without influencing routing.

    Total latency is queue delay plus service time. The collector records
    outcomes at assignment time when supplied to ``Simulator.run``; this is
    independent of delayed policy feedback, which arrives at completion.
    """

    def __init__(self) -> None:
        self.reset()

    def record(self, outcome: RequestOutcome) -> None:
        """Record one outcome without modifying it."""
        self._total_requests += 1
        if outcome.succeeded:
            self._successful_requests += 1
        else:
            self._failed_requests += 1

        total_latency = outcome.total_latency
        self._total_latency += total_latency
        self._total_latencies.append(total_latency)
        self._total_queue_delay += outcome.queue_delay
        self._total_service_time += outcome.service_time
        self._total_cost += outcome.cost
        self._server_request_counts[outcome.server_id] = (
            self._server_request_counts.get(outcome.server_id, 0) + 1
        )

    def record_many(self, outcomes: Iterable[RequestOutcome]) -> None:
        """Record every outcome from an iterable in its supplied order."""
        for outcome in outcomes:
            self.record(outcome)

    def summary(self) -> SimulationMetrics:
        """Return a snapshot summary of the currently recorded outcomes.

        Raises:
            ValueError: If no outcomes have been recorded.
        """
        if self._total_requests == 0:
            raise ValueError("cannot summarize metrics without recorded outcomes")

        request_count = self._total_requests
        sorted_latencies = sorted(self._total_latencies)
        p95_index = ceil(0.95 * request_count) - 1

        return SimulationMetrics(
            total_requests=request_count,
            successful_requests=self._successful_requests,
            failed_requests=self._failed_requests,
            mean_total_latency=self._total_latency / request_count,
            p95_total_latency=sorted_latencies[p95_index],
            mean_queue_delay=self._total_queue_delay / request_count,
            mean_service_time=self._total_service_time / request_count,
            failure_rate=self._failed_requests / request_count,
            total_cost=self._total_cost,
            mean_cost_per_request=self._total_cost / request_count,
            server_request_counts=dict(self._server_request_counts),
        )

    def reset(self) -> None:
        """Clear every recorded observation and aggregate."""
        self._total_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._total_latency = 0.0
        self._total_queue_delay = 0.0
        self._total_service_time = 0.0
        self._total_cost = 0.0
        self._total_latencies: list[float] = []
        self._server_request_counts: dict[int, int] = {}
