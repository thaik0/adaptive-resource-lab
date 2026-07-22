"""Orchestration for the first resource-allocation simulator."""

from __future__ import annotations

import random
from collections.abc import Sequence
from heapq import heappop, heappush

from .metrics import MetricsCollector
from .models import Request, RequestOutcome, ServerConfig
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
    ) -> None:
        self._server_configs = tuple(
            server.config if isinstance(server, Server) else server
            for server in servers
        )
        self.policy = policy
        self.seed = seed
        self.servers = [Server(config) for config in self._server_configs]
        self._rng = random.Random(seed)

    def run(
        self,
        requests: Sequence[Request],
        metrics_collector: MetricsCollector | None = None,
    ) -> list[RequestOutcome]:
        """Route and process requests, optionally streaming outcomes to metrics.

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
        for request in sorted(requests, key=lambda item: item.arrival_time):
            while (
                pending_feedback
                and pending_feedback[0][0] <= request.arrival_time
            ):
                _, _, completed_outcome = heappop(pending_feedback)
                self._observe(completed_outcome)

            for server in self.servers:
                server.refresh_state(request.arrival_time)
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
            outcome = self.servers[server_index].process(request, self._rng)
            if metrics_collector is not None:
                metrics_collector.record(outcome)
            outcomes.append(outcome)
            heappush(
                pending_feedback,
                (outcome.completion_time, feedback_sequence, outcome),
            )
            feedback_sequence += 1

        while pending_feedback:
            _, _, completed_outcome = heappop(pending_feedback)
            self._observe(completed_outcome)

        return outcomes

    def _reset_for_run(self) -> None:
        """Reset all simulator-managed state before a run."""
        self._rng = random.Random(self.seed)
        for server in self.servers:
            server.reset()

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

    def _validate_servers(self) -> None:
        """Check the server collection before a run."""
        if not self.servers:
            raise ValueError("simulator requires at least one server")

        server_ids = [server.config.server_id for server in self.servers]
        if len(server_ids) != len(set(server_ids)):
            raise ValueError("simulator requires unique server IDs")

    @staticmethod
    def _validate_request_ids(requests: Sequence[Request]) -> None:
        """Check that every request has a unique identifier."""
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("simulator requires unique request IDs")
