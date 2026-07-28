"""Stable policy identifiers for config-driven experiment runs.

The canonical experiments retain their human-readable policy labels. This
module provides the small, explicit translation from JSON-safe identifiers to
those labels and to fresh policy factories.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .policies import (
    ContextualQueueAwareUCBPolicy,
    EpsilonGreedyPolicy,
    LeastLoadedPolicy,
    QueueAwareUCBPolicy,
    RandomPolicy,
    RoundRobinPolicy,
    RoutingPolicy,
    SlidingWindowUCBPolicy,
    UCBPolicy,
)

PolicyFactory = Callable[[], RoutingPolicy]


@dataclass(frozen=True)
class PolicyDefinition:
    """One policy available through a stable configuration identifier."""

    identifier: str
    display_name: str
    factory: PolicyFactory
    supported_experiments: frozenset[str]


_STANDARD_EXPERIMENTS = frozenset({"baseline", "regime_change", "heterogeneous"})

_POLICY_REGISTRY: dict[str, PolicyDefinition] = {
    "random": PolicyDefinition(
        identifier="random",
        display_name="Random",
        factory=RandomPolicy,
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "round_robin": PolicyDefinition(
        identifier="round_robin",
        display_name="Round Robin",
        factory=RoundRobinPolicy,
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "least_loaded": PolicyDefinition(
        identifier="least_loaded",
        display_name="Least Loaded",
        factory=LeastLoadedPolicy,
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "epsilon_greedy": PolicyDefinition(
        identifier="epsilon_greedy",
        display_name="Epsilon Greedy",
        factory=lambda: EpsilonGreedyPolicy(epsilon=0.1),
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "ucb": PolicyDefinition(
        identifier="ucb",
        display_name="UCB",
        factory=lambda: UCBPolicy(alpha=1.0),
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "queue_aware_ucb": PolicyDefinition(
        identifier="queue_aware_ucb",
        display_name="Queue-Aware UCB",
        factory=lambda: QueueAwareUCBPolicy(alpha=1.0),
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "sliding_window_ucb": PolicyDefinition(
        identifier="sliding_window_ucb",
        display_name="Sliding-Window UCB",
        factory=lambda: SlidingWindowUCBPolicy(alpha=1.0, window_size=50),
        supported_experiments=_STANDARD_EXPERIMENTS,
    ),
    "contextual_queue_aware_ucb": PolicyDefinition(
        identifier="contextual_queue_aware_ucb",
        display_name="Contextual Queue-Aware UCB",
        factory=lambda: ContextualQueueAwareUCBPolicy(alpha=1.0),
        supported_experiments=frozenset({"heterogeneous"}),
    ),
}

POLICY_REGISTRY: Mapping[str, PolicyDefinition] = MappingProxyType(_POLICY_REGISTRY)

BASELINE_POLICY_IDENTIFIERS = (
    "random",
    "round_robin",
    "least_loaded",
    "epsilon_greedy",
    "ucb",
    "queue_aware_ucb",
    "sliding_window_ucb",
)
HETEROGENEOUS_POLICY_IDENTIFIERS = (
    *BASELINE_POLICY_IDENTIFIERS,
    "contextual_queue_aware_ucb",
)


def policy_definition(identifier: str) -> PolicyDefinition:
    """Return a policy definition or a clear error for an unknown identifier."""
    try:
        return POLICY_REGISTRY[identifier]
    except KeyError as error:
        valid_identifiers = ", ".join(POLICY_REGISTRY)
        raise ValueError(
            f"unknown policy {identifier!r}; expected one of {valid_identifiers}"
        ) from error


def policy_display_name(identifier: str) -> str:
    """Return the canonical human-readable label for one policy identifier."""
    return policy_definition(identifier).display_name


def build_policy_from_identifier(identifier: str) -> RoutingPolicy:
    """Build a fresh canonical policy instance for one stable identifier."""
    return policy_definition(identifier).factory()


def is_policy_supported_by_experiment(identifier: str, experiment: str) -> bool:
    """Return whether a policy belongs to a canonical experiment family."""
    return experiment in policy_definition(identifier).supported_experiments
