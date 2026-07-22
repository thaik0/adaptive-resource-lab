"""Routing policies for the simple resource-allocation simulator."""

from __future__ import annotations

import random
from typing import Protocol, Sequence

from .models import Request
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


class RandomPolicy:
    """Route each request uniformly at random across the provided servers."""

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
