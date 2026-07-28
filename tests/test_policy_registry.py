from __future__ import annotations

import pytest

from adaptive_resource_lab.policies import (
    ContextualQueueAwareUCBPolicy,
    EpsilonGreedyPolicy,
    LeastLoadedPolicy,
    QueueAwareUCBPolicy,
    RandomPolicy,
    RoundRobinPolicy,
    SlidingWindowUCBPolicy,
    UCBPolicy,
)
from adaptive_resource_lab.policy_registry import (
    POLICY_REGISTRY,
    build_policy_from_identifier,
    is_policy_supported_by_experiment,
    policy_display_name,
)


@pytest.mark.parametrize(
    ("identifier", "policy_type", "display_name"),
    [
        ("random", RandomPolicy, "Random"),
        ("round_robin", RoundRobinPolicy, "Round Robin"),
        ("least_loaded", LeastLoadedPolicy, "Least Loaded"),
        ("epsilon_greedy", EpsilonGreedyPolicy, "Epsilon Greedy"),
        ("ucb", UCBPolicy, "UCB"),
        ("queue_aware_ucb", QueueAwareUCBPolicy, "Queue-Aware UCB"),
        ("sliding_window_ucb", SlidingWindowUCBPolicy, "Sliding-Window UCB"),
        (
            "contextual_queue_aware_ucb",
            ContextualQueueAwareUCBPolicy,
            "Contextual Queue-Aware UCB",
        ),
    ],
)
def test_stable_identifiers_build_the_expected_fresh_policy_type(
    identifier: str, policy_type: type[object], display_name: str
) -> None:
    first = build_policy_from_identifier(identifier)
    second = build_policy_from_identifier(identifier)

    assert isinstance(first, policy_type)
    assert isinstance(second, policy_type)
    assert first is not second
    assert policy_display_name(identifier) == display_name


def test_registry_factories_preserve_canonical_hyperparameters() -> None:
    epsilon_greedy = build_policy_from_identifier("epsilon_greedy")
    ucb = build_policy_from_identifier("ucb")
    queue_aware_ucb = build_policy_from_identifier("queue_aware_ucb")
    sliding_window_ucb = build_policy_from_identifier("sliding_window_ucb")
    contextual = build_policy_from_identifier("contextual_queue_aware_ucb")

    assert isinstance(epsilon_greedy, EpsilonGreedyPolicy)
    assert isinstance(ucb, UCBPolicy)
    assert isinstance(queue_aware_ucb, QueueAwareUCBPolicy)
    assert isinstance(sliding_window_ucb, SlidingWindowUCBPolicy)
    assert isinstance(contextual, ContextualQueueAwareUCBPolicy)
    assert epsilon_greedy.epsilon == 0.1
    assert ucb.alpha == 1.0
    assert queue_aware_ucb.alpha == 1.0
    assert sliding_window_ucb.alpha == 1.0
    assert sliding_window_ucb.window_size == 50
    assert contextual.alpha == 1.0


def test_contextual_policy_is_heterogeneous_only() -> None:
    assert not is_policy_supported_by_experiment(
        "contextual_queue_aware_ucb", "baseline"
    )
    assert not is_policy_supported_by_experiment(
        "contextual_queue_aware_ucb", "regime_change"
    )
    assert is_policy_supported_by_experiment(
        "contextual_queue_aware_ucb", "heterogeneous"
    )
    assert all(POLICY_REGISTRY[identifier].factory() is not POLICY_REGISTRY[identifier].factory() for identifier in POLICY_REGISTRY)
