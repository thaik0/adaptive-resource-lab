"""Routing policies for the simple resource-allocation simulator."""

from __future__ import annotations

import random
from typing import Protocol, Sequence

from .models import Request, RequestOutcome
from .server import Server


class RoutingPolicy(Protocol):
    """Select the index of a server to receive a request."""

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Return the chosen server's index in *servers*."""

    def observe(self, outcome: RequestOutcome) -> None:
        """Receive one request outcome after its simulated completion."""


class RandomPolicy:
    """Route each request uniformly at random across the provided servers."""

    def observe(self, outcome: RequestOutcome) -> None:
        """Ignore completed outcomes because this policy does not learn."""

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Return a uniformly selected server index."""
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")
        return rng.randrange(len(servers))


class RoundRobinPolicy:
    """Route requests through server indexes in repeating sequence."""

    def __init__(self) -> None:
        self._next_index = 0

    def reset(self) -> None:
        """Return the next selection to index zero."""
        self._next_index = 0

    def observe(self, outcome: RequestOutcome) -> None:
        """Ignore completed outcomes because this policy does not learn."""

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Return the next server index in round-robin order."""
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")

        selected_index = self._next_index % len(servers)
        self._next_index = (selected_index + 1) % len(servers)
        return selected_index


class LeastLoadedPolicy:
    """Route to the server with the fewest currently outstanding requests.

    Load is ``ServerState.total_requests_in_system``: active and queued
    requests together. Equal loads select the lowest server index.
    """

    def observe(self, outcome: RequestOutcome) -> None:
        """Ignore completed outcomes because this policy does not learn."""

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Return the lowest-indexed server with the smallest visible load."""
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")
        return min(
            range(len(servers)),
            key=lambda index: servers[index].state.total_requests_in_system,
        )


class EpsilonGreedyPolicy:
    """Learn intrinsic service speed with delayed epsilon-greedy feedback.

    This policy intentionally estimates only ``RequestOutcome.service_time``.
    It does not consider queue state, so concentrating work on an apparently
    fast server can create substantial queue delay.
    """

    def __init__(self, epsilon: float = 0.1) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0.0 and 1.0 inclusive")

        self.epsilon = epsilon
        self.reset()

    @property
    def observation_counts(self) -> dict[int, int]:
        """Return a copy of the completed-outcome count for each observed server."""
        return dict(self._observation_counts)

    @property
    def estimated_mean_service_times(self) -> dict[int, float]:
        """Return a copy of each observed server's running mean service time."""
        return dict(self._estimated_mean_service_times)

    def reset(self) -> None:
        """Clear all learned observations and service-time estimates."""
        self._observation_counts: dict[int, int] = {}
        self._estimated_mean_service_times: dict[int, float] = {}

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Select an unobserved server, then use epsilon-greedy routing."""
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")

        for index, server in enumerate(servers):
            if self._observation_counts.get(server.config.server_id, 0) == 0:
                return index

        if rng.random() < self.epsilon:
            return rng.randrange(len(servers))

        return min(
            range(len(servers)),
            key=lambda index: self._estimated_mean_service_times[
                servers[index].config.server_id
            ],
        )

    def observe(self, outcome: RequestOutcome) -> None:
        """Update one server's incremental mean service time from a completion."""
        server_id = outcome.server_id
        old_count = self._observation_counts.get(server_id, 0)
        new_count = old_count + 1
        old_mean = self._estimated_mean_service_times.get(server_id, 0.0)

        self._observation_counts[server_id] = new_count
        self._estimated_mean_service_times[server_id] = old_mean + (
            outcome.service_time - old_mean
        ) / new_count
