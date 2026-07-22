import random

import pytest

from adaptive_resource_lab import (
    EpsilonGreedyPolicy,
    LeastLoadedPolicy,
    RandomPolicy,
    Request,
    RequestOutcome,
    RoundRobinPolicy,
    Server,
    ServerConfig,
    UCBPolicy,
)


def make_servers(count: int) -> list[Server]:
    return [
        Server(
            ServerConfig(
                server_id=index,
                mean_service_time=1.0,
                cost_per_request=0.0,
                failure_probability=0.0,
            )
        )
        for index in range(count)
    ]


def make_outcome(
    server_id: int,
    service_time: float,
    *,
    succeeded: bool = True,
    start_time: float = 0.0,
    queue_delay: float = 0.0,
) -> RequestOutcome:
    return RequestOutcome(
        request_id=0,
        server_id=server_id,
        start_time=start_time,
        completion_time=start_time + service_time,
        queue_delay=queue_delay,
        service_time=service_time,
        cost=0.0,
        succeeded=succeeded,
    )


def test_random_policy_returns_valid_indexes() -> None:
    policy = RandomPolicy()
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)

    selections = [policy.select_server(request, servers, random.Random(seed)) for seed in range(10)]

    assert all(0 <= selection < len(servers) for selection in selections)


def test_random_policy_is_deterministic_with_the_same_seed() -> None:
    policy = RandomPolicy()
    servers = make_servers(4)
    requests = [Request(request_id=index, arrival_time=float(index)) for index in range(6)]
    first_rng = random.Random(16)
    second_rng = random.Random(16)

    first = [policy.select_server(request, servers, first_rng) for request in requests]
    second = [policy.select_server(request, servers, second_rng) for request in requests]

    assert first == second


def test_round_robin_cycles_through_each_server_index() -> None:
    policy = RoundRobinPolicy()
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)

    selections = [policy.select_server(request, servers, random.Random(0)) for _ in range(8)]

    assert selections == [0, 1, 2, 0, 1, 2, 0, 1]


def test_round_robin_reset_restarts_at_zero() -> None:
    policy = RoundRobinPolicy()
    servers = make_servers(2)
    request = Request(request_id=0, arrival_time=0.0)

    policy.select_server(request, servers, random.Random(0))
    policy.select_server(request, servers, random.Random(0))
    policy.reset()

    assert policy.select_server(request, servers, random.Random(0)) == 0


@pytest.mark.parametrize("epsilon", (-0.1, 1.1))
def test_epsilon_greedy_rejects_epsilon_outside_the_unit_interval(
    epsilon: float,
) -> None:
    with pytest.raises(ValueError, match="epsilon"):
        EpsilonGreedyPolicy(epsilon=epsilon)


def test_epsilon_greedy_selects_unobserved_servers_by_sequence_index() -> None:
    policy = EpsilonGreedyPolicy(epsilon=0.0)
    servers = [
        Server(ServerConfig(20, 1.0, 0.0, 0.0)),
        Server(ServerConfig(10, 1.0, 0.0, 0.0)),
        Server(ServerConfig(30, 1.0, 0.0, 0.0)),
    ]
    policy.observe(make_outcome(server_id=20, service_time=1.0))

    selected = policy.select_server(
        Request(request_id=0, arrival_time=0.0), servers, random.Random(0)
    )

    assert selected == 1


def test_epsilon_greedy_rejects_an_empty_server_collection() -> None:
    with pytest.raises(ValueError, match="empty server collection"):
        EpsilonGreedyPolicy().select_server(
            Request(request_id=0, arrival_time=0.0), [], random.Random(0)
        )


def test_epsilon_greedy_learns_running_means_by_server_id_and_breaks_ties_by_index() -> None:
    policy = EpsilonGreedyPolicy(epsilon=0.0)
    servers = [
        Server(ServerConfig(20, 1.0, 0.0, 0.0)),
        Server(ServerConfig(10, 1.0, 0.0, 0.0)),
        Server(ServerConfig(30, 1.0, 0.0, 0.0)),
    ]
    policy.observe(make_outcome(server_id=20, service_time=1.0))
    policy.observe(make_outcome(server_id=20, service_time=3.0, succeeded=False))
    policy.observe(make_outcome(server_id=10, service_time=2.0))
    policy.observe(make_outcome(server_id=30, service_time=5.0))

    selected = policy.select_server(
        Request(request_id=0, arrival_time=0.0), servers, random.Random(0)
    )
    counts = policy.observation_counts
    estimates = policy.estimated_mean_service_times
    counts[20] = 100
    estimates[20] = 100.0

    assert selected == 0
    assert policy.observation_counts == {20: 2, 10: 1, 30: 1}
    assert policy.estimated_mean_service_times == {20: 2.0, 10: 2.0, 30: 5.0}


class FixedEpsilonRng:
    """RNG stand-in that makes the exploration branch explicit."""

    def __init__(self, random_value: float, route_index: int) -> None:
        self.random_value = random_value
        self.route_index = route_index
        self.random_calls = 0
        self.randrange_calls = 0

    def random(self) -> float:
        self.random_calls += 1
        return self.random_value

    def randrange(self, stop: int) -> int:
        self.randrange_calls += 1
        assert 0 <= self.route_index < stop
        return self.route_index


def test_epsilon_greedy_explores_uniformly_after_every_server_is_observed() -> None:
    policy = EpsilonGreedyPolicy(epsilon=0.5)
    servers = make_servers(3)
    for server_id in range(3):
        policy.observe(make_outcome(server_id=server_id, service_time=1.0))
    rng = FixedEpsilonRng(random_value=0.25, route_index=2)

    selected = policy.select_server(
        Request(request_id=0, arrival_time=0.0), servers, rng  # type: ignore[arg-type]
    )

    assert selected == 2
    assert rng.random_calls == 1
    assert rng.randrange_calls == 1


def test_epsilon_greedy_reset_clears_its_learned_state() -> None:
    policy = EpsilonGreedyPolicy()
    policy.observe(make_outcome(server_id=4, service_time=3.0))

    policy.reset()

    assert policy.observation_counts == {}
    assert policy.estimated_mean_service_times == {}


@pytest.mark.parametrize(
    "policy", [RandomPolicy(), RoundRobinPolicy(), LeastLoadedPolicy()]
)
def test_non_learning_policies_ignore_observations(
    policy: RandomPolicy | RoundRobinPolicy | LeastLoadedPolicy,
) -> None:
    assert policy.observe(make_outcome(server_id=0, service_time=1.0)) is None


@pytest.mark.parametrize(
    "policy", [RandomPolicy(), RoundRobinPolicy(), LeastLoadedPolicy()]
)
def test_policies_reject_empty_server_collections(
    policy: RandomPolicy | RoundRobinPolicy | LeastLoadedPolicy,
) -> None:
    with pytest.raises(ValueError, match="empty server collection"):
        policy.select_server(
            Request(request_id=0, arrival_time=0.0), [], random.Random(0)
        )


def test_least_loaded_policy_selects_an_idle_server_over_a_busy_server() -> None:
    servers = make_servers(2)
    servers[0].state.active_requests = 1

    selected = LeastLoadedPolicy().select_server(
        Request(request_id=0, arrival_time=0.0), servers, random.Random(0)
    )

    assert selected == 1


def test_least_loaded_policy_selects_the_fewest_outstanding_requests() -> None:
    servers = make_servers(3)
    servers[0].state.active_requests = 1
    servers[0].state.queued_requests = 2
    servers[1].state.active_requests = 1
    servers[2].state.active_requests = 1
    servers[2].state.queued_requests = 1

    selected = LeastLoadedPolicy().select_server(
        Request(request_id=0, arrival_time=0.0), servers, random.Random(0)
    )

    assert selected == 1


def test_least_loaded_policy_counts_active_and_queued_requests_together() -> None:
    servers = make_servers(2)
    servers[0].state.active_requests = 1
    servers[0].state.queued_requests = 1
    servers[1].state.active_requests = 1

    selected = LeastLoadedPolicy().select_server(
        Request(request_id=0, arrival_time=0.0), servers, random.Random(0)
    )

    assert selected == 1


def test_least_loaded_policy_breaks_equal_load_ties_by_lowest_index() -> None:
    servers = make_servers(3)
    for server in servers:
        server.state.active_requests = 1

    selected = LeastLoadedPolicy().select_server(
        Request(request_id=0, arrival_time=0.0), servers, random.Random(0)
    )

    assert selected == 0


def test_least_loaded_policy_is_deterministic_and_does_not_modify_state() -> None:
    policy = LeastLoadedPolicy()
    servers = make_servers(2)
    servers[0].state.active_requests = 1
    servers[0].state.queued_requests = 2
    before = [
        (
            server.state.active_requests,
            server.state.queued_requests,
            server.state.completed_requests,
            server.state.failed_requests,
            server.next_available_time,
        )
        for server in servers
    ]

    selections = [
        policy.select_server(Request(request_id=index, arrival_time=0.0), servers, random.Random(index))
        for index in range(5)
    ]

    after = [
        (
            server.state.active_requests,
            server.state.queued_requests,
            server.state.completed_requests,
            server.state.failed_requests,
            server.next_available_time,
        )
        for server in servers
    ]
    assert selections == [1, 1, 1, 1, 1]
    assert after == before


@pytest.mark.parametrize("alpha", (-0.1, float("inf"), float("-inf"), float("nan")))
def test_ucb_rejects_negative_or_nonfinite_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        UCBPolicy(alpha=alpha)


def test_ucb_accepts_default_and_zero_alpha() -> None:
    assert UCBPolicy().alpha == 1.0
    assert UCBPolicy(alpha=0.0).alpha == 0.0


def test_ucb_rejects_an_empty_server_collection() -> None:
    with pytest.raises(ValueError, match="empty server collection"):
        UCBPolicy().select_server(
            Request(request_id=0, arrival_time=0.0), [], random.Random(0)
        )


def test_ucb_cold_start_assigns_each_server_once_before_reusing_one() -> None:
    policy = UCBPolicy()
    servers = [
        Server(ServerConfig(20, 1.0, 0.0, 0.0)),
        Server(ServerConfig(10, 1.0, 0.0, 0.0)),
        Server(ServerConfig(30, 1.0, 0.0, 0.0)),
    ]
    request = Request(request_id=0, arrival_time=0.0)

    selections = [
        policy.select_server(request, servers, random.Random(index))
        for index in range(5)
    ]

    assert selections == [0, 1, 2, 0, 1]
    assert policy.selection_counts == {20: 2, 10: 2, 30: 1}
    assert policy.observation_counts == {}
    assert policy.estimated_mean_service_times == {}


def test_ucb_observations_update_independent_running_means_without_assigning() -> None:
    policy = UCBPolicy()
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    selection_counts = policy.selection_counts

    policy.observe(make_outcome(0, 1.0, queue_delay=50.0))
    policy.observe(make_outcome(0, 3.0, succeeded=False, start_time=8.0))
    policy.observe(make_outcome(1, 5.0, queue_delay=0.25))

    assert policy.selection_counts == selection_counts
    assert policy.observation_counts == {0: 2, 1: 1}
    assert policy.estimated_mean_service_times == {0: 2.0, 1: 5.0}


def test_ucb_statistics_are_copied_and_reset_clears_all_learned_state() -> None:
    policy = UCBPolicy(alpha=0.5)
    servers = make_servers(2)
    request = Request(request_id=0, arrival_time=0.0)
    policy.select_server(request, servers, random.Random(0))
    policy.select_server(request, servers, random.Random(0))
    policy.observe(make_outcome(0, 2.0))

    selection_counts = policy.selection_counts
    observation_counts = policy.observation_counts
    estimates = policy.estimated_mean_service_times
    selection_counts[0] = 100
    observation_counts[0] = 100
    estimates[0] = 100.0
    policy.reset()

    assert policy.alpha == 0.5
    assert policy.selection_counts == {}
    assert policy.observation_counts == {}
    assert policy.estimated_mean_service_times == {}
    assert policy.select_server(request, servers, random.Random(0)) == 0


def test_ucb_prefers_the_less_observed_server_when_means_are_equal() -> None:
    policy = UCBPolicy()
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(1, 1.0))
    policy.observe(make_outcome(2, 10.0))

    assert policy.select_server(request, servers, random.Random(0)) == 1


def test_ucb_prefers_lower_mean_when_observation_counts_are_equal() -> None:
    policy = UCBPolicy()
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(1, 2.0))
    policy.observe(make_outcome(2, 3.0))

    assert policy.select_server(request, servers, random.Random(0)) == 0


def test_ucb_with_zero_alpha_is_greedy_after_cold_start() -> None:
    policy = UCBPolicy(alpha=0.0)
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    policy.observe(make_outcome(0, 3.0))
    policy.observe(make_outcome(1, 1.0))
    policy.observe(make_outcome(2, 2.0))

    assert policy.select_server(request, servers, random.Random(0)) == 1


def test_ucb_can_explore_a_less_observed_server_with_a_large_bonus() -> None:
    policy = UCBPolicy(alpha=4.0)
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    for _ in range(10):
        policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(1, 2.0))
    policy.observe(make_outcome(2, 20.0))

    assert policy.select_server(request, servers, random.Random(0)) == 1


def test_ucb_breaks_equal_scores_by_sequence_index() -> None:
    policy = UCBPolicy(alpha=1.0)
    servers = make_servers(2)
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(1, 1.0))

    assert policy.select_server(request, servers, random.Random(0)) == 0


def test_ucb_selection_uses_neither_queue_state_nor_hidden_server_speed() -> None:
    policy = UCBPolicy(alpha=0.0)
    servers = [
        Server(ServerConfig(20, 0.01, 0.0, 0.0)),
        Server(ServerConfig(10, 100.0, 0.0, 0.0)),
    ]
    servers[0].state.active_requests = 0
    servers[1].state.active_requests = 1
    servers[1].state.queued_requests = 100
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, random.Random(0))
    policy.observe(make_outcome(20, 2.0))
    policy.observe(make_outcome(10, 1.0))

    assert policy.select_server(request, servers, random.Random(0)) == 1


class ForbiddenRng:
    """Raise if a queue-blind deterministic policy tries to use RNG state."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"UCBPolicy unexpectedly accessed rng.{name}")


def test_ucb_is_rng_independent_and_reset_restores_cold_start_order() -> None:
    policy = UCBPolicy()
    servers = make_servers(2)
    request = Request(request_id=0, arrival_time=0.0)

    first = policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
    second = policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
    policy.reset()
    reset_first = policy.select_server(
        request, servers, ForbiddenRng()  # type: ignore[arg-type]
    )

    assert (first, second, reset_first) == (0, 1, 0)
