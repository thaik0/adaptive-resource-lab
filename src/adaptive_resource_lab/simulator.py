"""Deterministic event-driven resource-allocation simulation."""

from __future__ import annotations

import random
from collections.abc import Sequence
from heapq import heappop, heappush

from .metrics import MetricsCollector
from .models import Request, RequestOutcome, ServerConfig, ServiceTimeChange
from .policies import RoutingPolicy
from .server import Server


class Simulator:
    """Simulate request routing across single-capacity servers.

    The simulator owns fresh internal server state, even when ``Server``
    instances are supplied. Each ``run`` resets that state, re-creates its
    dedicated random number generator from ``seed``, and resets policies that
    provide a ``reset`` method. As a result, repeated calls with the same
    requests return the same outcomes for the built-in policies.
    """

    def __init__(
        self,
        servers: Sequence[ServerConfig | Server],
        policy: RoutingPolicy,
        seed: int | None = None,
        service_time_changes: Sequence[ServiceTimeChange] | None = None,
    ) -> None:
        self._server_configs = tuple(
            server.config if isinstance(server, Server) else server
            for server in servers
        )
        self.policy = policy
        self.seed = seed
        self.servers = [Server(config) for config in self._server_configs]
        self._rng = random.Random(seed)
        self._service_time_changes = tuple(service_time_changes or ())
        self._next_service_time_change_index = 0
        self._validate_service_time_changes()

    def run(
        self,
        requests: Sequence[Request],
        metrics_collector: MetricsCollector | None = None,
    ) -> list[RequestOutcome]:
        """Route and process requests, optionally streaming outcomes to metrics.

        For each arrival, the simulator first delivers completion feedback due
        by that time, applies due hidden environment changes, and advances due
        completion events into policy-visible queue state. It then asks the
        policy for an assignment. Completion events replace the former
        all-server refresh while preserving the selected server's
        pre-assignment state contract. Feedback for a new assignment remains
        withheld until completion.

        Outcomes are still returned in stable arrival-time order. A supplied
        collector is never reset; callers own its lifecycle and may accumulate
        metrics across multiple runs.
        """
        self._validate_servers()
        self._validate_request_ids(requests)
        self._reset_for_run()

        outcomes: list[RequestOutcome] = []
        pending_feedback: list[tuple[float, int, RequestOutcome]] = []
        feedback_sequence = 0
        pending_completions: list[tuple[float, int, int]] = []
        completion_sequence = 0
        for request in sorted(requests, key=lambda item: item.arrival_time):
            while (
                pending_feedback
                and pending_feedback[0][0] <= request.arrival_time
            ):
                _, _, completed_outcome = heappop(pending_feedback)
                self._observe(completed_outcome)

            self._apply_pending_service_time_changes(request.arrival_time)
            self._advance_completion_events(
                pending_completions, request.arrival_time
            )
            server_index = self.policy.select_server(request, self.servers, self._rng)
            if (
                not isinstance(server_index, int)
                or isinstance(server_index, bool)
                or not 0 <= server_index < len(self.servers)
            ):
                raise ValueError(
                    "routing policy returned invalid server index "
                    f"{server_index}; expected an index from 0 to {len(self.servers) - 1}"
                )
            outcome = self.servers[server_index].process(
                request, self._rng, state_is_current=True
            )
            if metrics_collector is not None:
                metrics_collector.record(outcome)
            outcomes.append(outcome)
            heappush(
                pending_feedback,
                (outcome.completion_time, feedback_sequence, outcome),
            )
            feedback_sequence += 1
            heappush(
                pending_completions,
                (outcome.completion_time, completion_sequence, server_index),
            )
            completion_sequence += 1

        while pending_feedback:
            _, _, completed_outcome = heappop(pending_feedback)
            self._observe(completed_outcome)

        return outcomes

    def _advance_completion_events(
        self,
        pending_completions: list[tuple[float, int, int]],
        current_time: float,
    ) -> None:
        """Make every completion through ``current_time`` visible to policies.

        Entries are ``(completion_time, sequence, server_index)``. The
        monotonic sequence makes equal-time completion processing deterministic
        without comparing server objects or outcomes. Delayed policy feedback
        deliberately remains in its separate heap.
        """
        while (
            pending_completions
            and pending_completions[0][0] <= current_time
        ):
            _, _, server_index = heappop(pending_completions)
            self.servers[server_index].complete_one()

    def _reset_for_run(self) -> None:
        """Reset all simulator-managed state before a run."""
        self._rng = random.Random(self.seed)
        for server in self.servers:
            server.reset()
        self._next_service_time_change_index = 0

        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()

    def _observe(self, outcome: RequestOutcome) -> None:
        """Deliver completed feedback when the policy supports observations.

        ``getattr`` retains runtime compatibility with small custom policies
        written before ``RoutingPolicy.observe`` was introduced.
        """
        observe = getattr(self.policy, "observe", None)
        if callable(observe):
            observe(outcome)

    def _apply_pending_service_time_changes(self, current_time: float) -> None:
        """Apply scheduled changes through ``current_time`` in caller order."""
        while (
            self._next_service_time_change_index < len(self._service_time_changes)
            and self._service_time_changes[self._next_service_time_change_index].time
            <= current_time
        ):
            change = self._service_time_changes[self._next_service_time_change_index]
            self._server_by_id(change.server_id).apply_service_time_change(
                change.new_mean_service_time
            )
            self._next_service_time_change_index += 1

    def _validate_servers(self) -> None:
        """Check the server collection before a run."""
        if not self.servers:
            raise ValueError("simulator requires at least one server")

        server_ids = [server.config.server_id for server in self.servers]
        if len(server_ids) != len(set(server_ids)):
            raise ValueError("simulator requires unique server IDs")

    def _validate_service_time_changes(self) -> None:
        """Validate the fixed schedule while preserving equal-time order.

        A scalar ``ServiceTimeChange`` has no unambiguous interpretation for a
        server whose hidden behavior is defined by three workload-specific
        means, so that combination is deliberately unsupported.
        """
        server_ids = {server.config.server_id for server in self.servers}
        profile_server_ids = {
            server.config.server_id
            for server in self.servers
            if server.config.workload_service_profile is not None
        }
        previous_time = -1.0
        for index, change in enumerate(self._service_time_changes):
            if not isinstance(change, ServiceTimeChange):
                raise TypeError(
                    "service_time_changes must contain ServiceTimeChange instances"
                )
            if change.server_id not in server_ids:
                raise ValueError(
                    "service-time change references unknown server ID "
                    f"{change.server_id}"
                )
            if change.server_id in profile_server_ids:
                raise ValueError(
                    "service-time changes cannot be combined with "
                    "workload-service profiles"
                )
            if change.time < previous_time:
                raise ValueError(
                    "service-time changes must be in nondecreasing time order; "
                    f"change at index {index} is out of order"
                )
            previous_time = change.time

    def _server_by_id(self, server_id: int) -> Server:
        """Find an already-validated simulation server by its public ID."""
        for server in self.servers:
            if server.config.server_id == server_id:
                return server
        raise RuntimeError(f"unknown server ID {server_id}")

    @staticmethod
    def _validate_request_ids(requests: Sequence[Request]) -> None:
        """Check that every request has a unique identifier."""
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("simulator requires unique request IDs")
