"""Single-capacity server behavior for the simulator."""

from __future__ import annotations

import random
from collections import deque
from math import isfinite

from .models import Request, RequestOutcome, ServerConfig, ServerState


class Server:
    """A capacity-one FIFO server with hidden sampling state and visible load.

    Policies inspect ``state`` but do not receive the server's current
    service-time mean. ``next_available_time`` serializes assigned work.
    """

    def __init__(self, config: ServerConfig) -> None:
        if config.capacity != 1:
            raise ValueError(
                "this simulator supports only ServerConfig.capacity == 1"
            )

        self.config = config
        self.state = ServerState()
        self.next_available_time = 0.0
        self._pending_completion_times: deque[float] = deque()
        self._outstanding_requests = 0
        self._current_mean_service_time = config.mean_service_time

    def reset(self) -> None:
        """Restore the server's mutable simulation state to its initial values."""
        self.state = ServerState()
        self.next_available_time = 0.0
        self._pending_completion_times.clear()
        self._outstanding_requests = 0
        self._current_mean_service_time = self.config.mean_service_time

    def apply_service_time_change(self, new_mean_service_time: float) -> None:
        """Update the hidden mean used to sample future request service times."""
        if self.config.workload_service_profile is not None:
            raise ValueError(
                "service-time changes cannot be applied to workload-profile servers"
            )
        if not isfinite(new_mean_service_time) or new_mean_service_time <= 0:
            raise ValueError(
                "new_mean_service_time must be finite and greater than zero"
            )
        self._current_mean_service_time = new_mean_service_time

    def refresh_state(self, current_time: float) -> None:
        """Discard completed work and update queue counts at ``current_time``.

        The first outstanding request is active; every later outstanding
        request is queued. Requests completing at ``current_time`` are no
        longer outstanding.
        """
        if not isfinite(current_time) or current_time < 0:
            raise ValueError("current_time must be finite and nonnegative")

        while (
            self._pending_completion_times
            and self._pending_completion_times[0] <= current_time
        ):
            self.complete_one()

    def complete_one(self) -> None:
        """Make this server's earliest scheduled completion policy-visible.

        The simulator calls this after removing a due completion event from
        its heap. ``refresh_state`` uses the same method for direct callers,
        preserving the standalone server API without letting either path
        remove the same completion twice. Completion visibility changes only
        active and queued load; it does not affect outcome counters, sampled
        service times, or ``next_available_time``.
        """
        if not self._pending_completion_times:
            raise RuntimeError("server has no pending completion to process")
        if self._outstanding_requests == 0:
            raise RuntimeError("server has no outstanding request to complete")

        self._pending_completion_times.popleft()
        self._outstanding_requests -= 1
        self._sync_visible_load()

    def process(
        self,
        request: Request,
        rng: random.Random,
        *,
        state_is_current: bool = False,
    ) -> RequestOutcome:
        """Process one request and return its simulated outcome.

        The request joins this server's first-come, first-served queue. Its
        completion time remains outstanding until completion visibility is
        advanced to that time. The currently active hidden mean is used only
        for this new assignment; a later service-time change cannot alter this
        outcome.

        Direct callers retain the defensive pre-assignment refresh. The
        simulator may set ``state_is_current`` only after it has advanced all
        completion events through this request's arrival time, before routing.
        Assignment updates visible load directly, so direct callers retain an
        immediately current state without an extra post-assignment scan.
        """
        if not state_is_current:
            self.refresh_state(request.arrival_time)
        start_time = max(request.arrival_time, self.next_available_time)
        queue_delay = start_time - request.arrival_time
        if self.config.workload_service_profile is None:
            # Keep this branch identical to pre-profile sampling so existing
            # workloads retain their seeded behavior exactly.
            mean_service_time = self._current_mean_service_time * request.size
        else:
            mean_service_time = (
                self.config.workload_service_profile.mean_for(request.workload_class)
                * request.size
            )
        service_time = rng.expovariate(1.0 / mean_service_time)
        succeeded = rng.random() >= self.config.failure_probability
        completion_time = start_time + service_time

        self.next_available_time = completion_time
        self._pending_completion_times.append(completion_time)
        self._outstanding_requests += 1
        self._sync_visible_load()
        if succeeded:
            self.state.completed_requests += 1
        else:
            self.state.failed_requests += 1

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

    def _sync_visible_load(self) -> None:
        """Derive capacity-one active and queued counts from outstanding work."""
        self.state.active_requests = min(self._outstanding_requests, 1)
        self.state.queued_requests = max(self._outstanding_requests - 1, 0)
