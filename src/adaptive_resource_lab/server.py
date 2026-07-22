"""Single-capacity server behavior for the simulator."""

from __future__ import annotations

import random

from .models import Request, RequestOutcome, ServerConfig, ServerState


class Server:
    """A capacity-one server that tracks its next available time."""

    def __init__(self, config: ServerConfig) -> None:
        if config.capacity != 1:
            raise ValueError(
                "this simulator supports only ServerConfig.capacity == 1"
            )

        self.config = config
        self.state = ServerState()
        self.next_available_time = 0.0

    def reset(self) -> None:
        """Restore the server's mutable simulation state to its initial values."""
        self.state = ServerState()
        self.next_available_time = 0.0

    def process(self, request: Request, rng: random.Random) -> RequestOutcome:
        """Process one request and return its simulated outcome.

        Assignments are processed atomically in this first simulator version, so
        queued and active request counts are zero when this method returns.
        """
        start_time = max(request.arrival_time, self.next_available_time)
        queue_delay = start_time - request.arrival_time
        mean_service_time = self.config.mean_service_time * request.size
        service_time = rng.expovariate(1.0 / mean_service_time)
        succeeded = rng.random() >= self.config.failure_probability
        completion_time = start_time + service_time

        self.next_available_time = completion_time
        self.state.active_requests += 1
        if succeeded:
            self.state.completed_requests += 1
        else:
            self.state.failed_requests += 1
        self.state.active_requests = 0
        self.state.queued_requests = 0

        return RequestOutcome(
            request_id=request.request_id,
            server_id=self.config.server_id,
            start_time=start_time,
            completion_time=completion_time,
            queue_delay=queue_delay,
            service_time=service_time,
            cost=self.config.cost_per_request,
            succeeded=succeeded,
        )
