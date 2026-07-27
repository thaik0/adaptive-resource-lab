import random
from types import SimpleNamespace

import pytest

from adaptive_resource_lab import (
    EpsilonGreedyPolicy,
    LeastLoadedPolicy,
    QueueAwareUCBPolicy,
    RandomPolicy,
    Request,
    RequestOutcome,
    RoundRobinPolicy,
    Server,
    ServerConfig,
    SlidingWindowUCBPolicy,
    Simulator,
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


@pytest.mark.parametrize("alpha", (-0.1, float("inf"), float("-inf"), float("nan")))
def test_queue_aware_ucb_rejects_negative_or_nonfinite_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        QueueAwareUCBPolicy(alpha=alpha)


def test_queue_aware_ucb_accepts_default_and_zero_alpha() -> None:
    assert QueueAwareUCBPolicy().alpha == 1.0
    assert QueueAwareUCBPolicy(alpha=0.0).alpha == 0.0


def test_queue_aware_ucb_rejects_an_empty_server_collection() -> None:
    with pytest.raises(ValueError, match="empty server collection"):
        QueueAwareUCBPolicy().select_server(
            Request(request_id=0, arrival_time=0.0), [], random.Random(0)
        )


def test_queue_aware_ucb_cold_start_and_unobserved_feedback_are_deterministic() -> None:
    policy = QueueAwareUCBPolicy()
    servers = [
        Server(ServerConfig(20, 1.0, 0.0, 0.0)),
        Server(ServerConfig(10, 1.0, 0.0, 0.0)),
        Server(ServerConfig(30, 1.0, 0.0, 0.0)),
    ]
    request = Request(request_id=0, arrival_time=0.0)

    assert [
        policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
        for _ in servers
    ] == [0, 1, 2]
    policy.observe(make_outcome(20, 1.0))

    # Servers without a completed observation remain eligible without reading
    # their hidden configurations; lowest selection count breaks their tie.
    assert policy.select_server(request, servers, ForbiddenRng()) == 1  # type: ignore[arg-type]
    assert policy.selection_counts == {20: 1, 10: 2, 30: 1}
    assert policy.observation_counts == {20: 1}


def test_queue_aware_ucb_learns_service_time_only_and_copies_statistics() -> None:
    policy = QueueAwareUCBPolicy()
    servers = make_servers(2)
    request = Request(request_id=0, arrival_time=0.0)
    policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
    policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]

    policy.observe(make_outcome(0, 1.0, queue_delay=50.0))
    policy.observe(make_outcome(0, 3.0, succeeded=False, start_time=20.0))
    policy.observe(make_outcome(1, 5.0, queue_delay=0.25))
    selection_counts = policy.selection_counts
    observation_counts = policy.observation_counts
    estimates = policy.estimated_mean_service_times
    selection_counts[0] = 100
    observation_counts[0] = 100
    estimates[0] = 100.0

    assert policy.selection_counts == {0: 1, 1: 1}
    assert policy.observation_counts == {0: 2, 1: 1}
    assert policy.estimated_mean_service_times == {0: 2.0, 1: 5.0}

    policy.reset()

    assert policy.observation_counts == {}
    assert policy.selection_counts == {}
    assert policy.estimated_mean_service_times == {}
    assert policy.select_server(request, servers, ForbiddenRng()) == 0  # type: ignore[arg-type]


def _warm_queue_aware_policy(
    policy: QueueAwareUCBPolicy,
    servers: list[Server],
    observations: tuple[tuple[int, float], ...],
) -> None:
    """Complete the same controlled cold start for queue-aware policy tests."""
    request = Request(request_id=0, arrival_time=0.0)
    for _ in servers:
        policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
    for server_id, service_time in observations:
        policy.observe(make_outcome(server_id, service_time))


def test_queue_aware_ucb_prefers_a_slower_idle_server_over_a_fast_busy_one() -> None:
    policy = QueueAwareUCBPolicy(alpha=0.0)
    servers = make_servers(2)
    _warm_queue_aware_policy(policy, servers, ((0, 0.8), (1, 1.2)))
    servers[0].state.active_requests = 1
    servers[0].state.queued_requests = 4

    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 1  # type: ignore[arg-type]


def test_queue_aware_ucb_uses_learned_speed_load_and_sequence_ties() -> None:
    faster_policy = QueueAwareUCBPolicy(alpha=0.0)
    faster_servers = make_servers(2)
    _warm_queue_aware_policy(faster_policy, faster_servers, ((0, 0.8), (1, 1.2)))
    assert faster_policy.select_server(Request(0, 0.0), faster_servers, ForbiddenRng()) == 0  # type: ignore[arg-type]

    lighter_policy = QueueAwareUCBPolicy(alpha=0.0)
    lighter_servers = make_servers(2)
    _warm_queue_aware_policy(lighter_policy, lighter_servers, ((0, 1.0), (1, 1.0)))
    lighter_servers[0].state.active_requests = 1
    lighter_servers[0].state.queued_requests = 1
    assert lighter_policy.select_server(Request(0, 0.0), lighter_servers, ForbiddenRng()) == 1  # type: ignore[arg-type]

    tie_policy = QueueAwareUCBPolicy(alpha=0.0)
    tie_servers = make_servers(2)
    _warm_queue_aware_policy(tie_policy, tie_servers, ((0, 1.0), (1, 1.0)))
    assert tie_policy.select_server(Request(0, 0.0), tie_servers, ForbiddenRng()) == 0  # type: ignore[arg-type]


def test_queue_aware_ucb_uncertainty_can_outweigh_a_slightly_worse_mean() -> None:
    policy = QueueAwareUCBPolicy(alpha=0.2)
    servers = make_servers(2)
    _warm_queue_aware_policy(
        policy,
        servers,
        ((0, 1.0),) * 10 + ((1, 1.2),),
    )

    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 1  # type: ignore[arg-type]


def test_queue_aware_ucb_clamps_negative_optimistic_service_time() -> None:
    policy = QueueAwareUCBPolicy(alpha=1.0)
    servers = make_servers(2)
    _warm_queue_aware_policy(policy, servers, ((0, 0.001), (1, 0.001)))

    assert policy._optimistic_service_time(0, 2) == pytest.approx(1e-9)


def test_queue_aware_ucb_needs_only_server_id_and_observable_queue_state() -> None:
    policy = QueueAwareUCBPolicy(alpha=0.0)
    servers = [
        SimpleNamespace(
            config=SimpleNamespace(server_id=20),
            state=SimpleNamespace(total_requests_in_system=5),
        ),
        SimpleNamespace(
            config=SimpleNamespace(server_id=10),
            state=SimpleNamespace(total_requests_in_system=0),
        ),
    ]
    request = Request(0, 0.0)
    for _ in servers:
        policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
    policy.observe(make_outcome(20, 0.8))
    policy.observe(make_outcome(10, 1.2))

    assert policy.select_server(request, servers, ForbiddenRng()) == 1  # type: ignore[arg-type]
    servers[0].state.total_requests_in_system = 0
    servers[1].state.total_requests_in_system = 5
    assert policy.select_server(request, servers, ForbiddenRng()) == 0  # type: ignore[arg-type]


class RecordingQueueAwareUCBPolicy(QueueAwareUCBPolicy):
    """Record feedback and visible queue state around real simulator decisions."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__(alpha=alpha)
        self.observations_before_selection: list[dict[int, int]] = []
        self.loads_before_selection: list[tuple[int, ...]] = []

    def select_server(
        self,
        request: Request,
        servers: list[Server],
        rng: random.Random,
    ) -> int:
        self.observations_before_selection.append(self.observation_counts)
        self.loads_before_selection.append(
            tuple(server.state.total_requests_in_system for server in servers)
        )
        return super().select_server(request, servers, rng)


def test_queue_aware_ucb_receives_delayed_feedback_and_visible_queues_from_simulator() -> None:
    seed = 36
    expected_rng = random.Random(seed)
    first_service_time = expected_rng.expovariate(1.0)
    expected_rng.random()
    policy = RecordingQueueAwareUCBPolicy(alpha=0.0)
    configs = [
        ServerConfig(0, 1.0, 0.5, 0.0),
        ServerConfig(1, 100.0, 0.5, 0.0),
    ]
    requests = [
        Request(request_id=0, arrival_time=0.0),
        Request(request_id=1, arrival_time=0.0),
        Request(request_id=2, arrival_time=first_service_time),
    ]

    outcomes = Simulator(configs, policy, seed=seed).run(requests)

    assert [outcome.request_id for outcome in outcomes] == [0, 1, 2]
    assert [outcome.server_id for outcome in outcomes] == [0, 1, 1]
    assert policy.observations_before_selection == [{}, {}, {0: 1}]
    assert policy.loads_before_selection == [(0, 0), (1, 0), (0, 1)]
    assert policy.selection_counts == {0: 1, 1: 2}
    assert policy.observation_counts == {0: 1, 1: 2}


@pytest.mark.parametrize("alpha", (-0.1, float("inf"), float("-inf"), float("nan")))
def test_sliding_window_ucb_rejects_negative_or_nonfinite_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        SlidingWindowUCBPolicy(alpha=alpha)


@pytest.mark.parametrize("window_size", (0, -1))
def test_sliding_window_ucb_rejects_window_sizes_below_one(window_size: int) -> None:
    with pytest.raises(ValueError, match="window_size"):
        SlidingWindowUCBPolicy(window_size=window_size)


@pytest.mark.parametrize("window_size", (1.0, "3", True, False))
def test_sliding_window_ucb_rejects_noninteger_or_boolean_window_sizes(
    window_size: object,
) -> None:
    with pytest.raises(TypeError, match="window_size"):
        SlidingWindowUCBPolicy(window_size=window_size)  # type: ignore[arg-type]


def test_sliding_window_ucb_accepts_defaults_zero_alpha_and_minimum_window() -> None:
    assert SlidingWindowUCBPolicy().alpha == 1.0
    assert SlidingWindowUCBPolicy().window_size == 50
    assert SlidingWindowUCBPolicy(alpha=0.0, window_size=1).alpha == 0.0


def test_sliding_window_ucb_rejects_an_empty_server_collection() -> None:
    with pytest.raises(ValueError, match="empty server collection"):
        SlidingWindowUCBPolicy().select_server(
            Request(request_id=0, arrival_time=0.0), [], random.Random(0)
        )


def _make_pending_selections(
    policy: SlidingWindowUCBPolicy,
    servers: list[Server],
    count: int,
) -> None:
    """Record a known number of policy selections before controlled feedback."""
    request = Request(request_id=0, arrival_time=0.0)
    for _ in range(count):
        policy.select_server(request, servers, random.Random(0))


def test_sliding_window_ucb_keeps_completion_order_and_evicts_globally_oldest() -> None:
    policy = SlidingWindowUCBPolicy(window_size=3)
    servers = make_servers(3)
    _make_pending_selections(policy, servers, 4)

    for server_id, service_time in ((0, 1.0), (1, 2.0), (0, 3.0), (2, 4.0)):
        policy.observe(make_outcome(server_id, service_time))

    assert policy.observation_window == ((1, 2.0), (0, 3.0), (2, 4.0))
    assert policy.window_observation_counts == {1: 1, 0: 1, 2: 1}
    assert policy.estimated_mean_service_times == {1: 2.0, 0: 3.0, 2: 4.0}
    assert policy.observation_counts == {0: 2, 1: 1, 2: 1}
    assert len(policy.observation_window) == 3


def test_sliding_window_ucb_eviction_updates_statistics_and_removes_empty_server() -> None:
    policy = SlidingWindowUCBPolicy(window_size=3)
    servers = make_servers(3)
    _make_pending_selections(policy, servers, 3)

    for server_id, service_time in ((0, 5.0), (1, 1.0), (2, 3.0)):
        policy.observe(make_outcome(server_id, service_time))

    _make_pending_selections(policy, servers, 1)
    policy.observe(make_outcome(1, 4.0))

    assert policy.observation_window == ((1, 1.0), (2, 3.0), (1, 4.0))
    assert policy.window_observation_counts == {1: 2, 2: 1}
    assert policy.estimated_mean_service_times == {1: 2.5, 2: 3.0}
    assert policy.observation_counts == {0: 1, 1: 2, 2: 1}


def test_sliding_window_ucb_returns_copied_diagnostics_and_immutable_window() -> None:
    policy = SlidingWindowUCBPolicy(window_size=3)
    servers = make_servers(2)
    _make_pending_selections(policy, servers, 2)
    policy.observe(make_outcome(0, 2.0))

    selection_counts = policy.selection_counts
    observation_counts = policy.observation_counts
    pending_counts = policy.pending_counts
    window_counts = policy.window_observation_counts
    estimates = policy.estimated_mean_service_times
    selection_counts[0] = 100
    observation_counts[0] = 100
    pending_counts[1] = 100
    window_counts[0] = 100
    estimates[0] = 100.0

    assert policy.observation_window == ((0, 2.0),)
    assert policy.selection_counts == {0: 1, 1: 1}
    assert policy.observation_counts == {0: 1}
    assert policy.pending_counts == {0: 0, 1: 1}
    assert policy.window_observation_counts == {0: 1}
    assert policy.estimated_mean_service_times == {0: 2.0}


def test_sliding_window_ucb_cold_start_and_pending_feedback_are_explicit() -> None:
    policy = SlidingWindowUCBPolicy()
    servers = [
        Server(ServerConfig(20, 1.0, 0.0, 0.0)),
        Server(ServerConfig(10, 1.0, 0.0, 0.0)),
        Server(ServerConfig(30, 1.0, 0.0, 0.0)),
    ]
    request = Request(request_id=0, arrival_time=0.0)

    selections = [
        policy.select_server(request, servers, random.Random(index))
        for index in range(3)
    ]

    assert selections == [0, 1, 2]
    assert policy.selection_counts == {20: 1, 10: 1, 30: 1}
    assert policy.pending_counts == {20: 1, 10: 1, 30: 1}
    policy.observe(make_outcome(10, 1.0))
    assert policy.pending_counts == {20: 1, 10: 0, 30: 1}

    with pytest.raises(ValueError, match="pending count"):
        policy.observe(make_outcome(10, 1.0))

    assert policy.pending_counts == {20: 1, 10: 0, 30: 1}


def test_sliding_window_ucb_waits_for_pending_refresh_feedback_then_refreshes() -> None:
    policy = SlidingWindowUCBPolicy(window_size=1)
    servers = make_servers(2)
    request = Request(request_id=0, arrival_time=0.0)

    assert policy.select_server(request, servers, random.Random(0)) == 0
    assert policy.select_server(request, servers, random.Random(0)) == 1
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(1, 2.0))

    assert policy.observation_window == ((1, 2.0),)
    assert policy.select_server(request, servers, random.Random(0)) == 0
    assert policy.pending_counts == {0: 1, 1: 0}
    assert policy.select_server(request, servers, random.Random(0)) == 1
    assert policy.pending_counts == {0: 1, 1: 1}


def test_sliding_window_ucb_uses_deterministic_fallback_when_all_feedback_is_pending() -> None:
    policy = SlidingWindowUCBPolicy()
    servers = make_servers(3)
    request = Request(request_id=0, arrival_time=0.0)

    for expected_index in range(3):
        assert policy.select_server(request, servers, random.Random(0)) == expected_index

    assert policy.select_server(request, servers, random.Random(0)) == 0
    assert policy.pending_counts == {0: 2, 1: 1, 2: 1}


def test_sliding_window_ucb_scores_recent_means_and_uncertainty_only() -> None:
    policy = SlidingWindowUCBPolicy(alpha=1.0, window_size=10)
    servers = make_servers(3)
    _make_pending_selections(policy, servers, 4)
    for server_id, service_time in ((0, 1.0), (0, 1.0), (1, 1.0), (2, 10.0)):
        policy.observe(make_outcome(server_id, service_time))

    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 1  # type: ignore[arg-type]

    greedy_policy = SlidingWindowUCBPolicy(alpha=0.0, window_size=10)
    _make_pending_selections(greedy_policy, servers, 3)
    for server_id, service_time in ((0, 3.0), (1, 1.0), (2, 2.0)):
        greedy_policy.observe(make_outcome(server_id, service_time))
    assert greedy_policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 1  # type: ignore[arg-type]


def test_sliding_window_ucb_breaks_equal_scores_by_sequence_index() -> None:
    policy = SlidingWindowUCBPolicy(alpha=1.0, window_size=10)
    servers = make_servers(2)
    _make_pending_selections(policy, servers, 2)
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(1, 1.0))

    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 0  # type: ignore[arg-type]


def test_sliding_window_ucb_scores_ignore_lifetime_observations_outside_window() -> None:
    policy = SlidingWindowUCBPolicy(alpha=0.0, window_size=2)
    servers = make_servers(2)
    _make_pending_selections(policy, servers, 3)
    policy.observe(make_outcome(0, 1.0))
    policy.observe(make_outcome(0, 100.0))
    policy.observe(make_outcome(1, 2.0))

    assert policy.observation_counts == {0: 2, 1: 1}
    assert policy.observation_window == ((0, 100.0), (1, 2.0))
    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 1  # type: ignore[arg-type]


def test_sliding_window_ucb_eviction_changes_scores_and_ignores_server_state() -> None:
    policy = SlidingWindowUCBPolicy(alpha=0.0, window_size=2)
    servers = [
        Server(ServerConfig(0, 100.0, 0.0, 0.0)),
        Server(ServerConfig(1, 0.01, 0.0, 0.0)),
    ]
    servers[0].state.active_requests = 1
    servers[0].state.queued_requests = 100
    _make_pending_selections(policy, servers, 3)
    policy.observe(make_outcome(0, 1.0, queue_delay=100.0))
    policy.observe(make_outcome(1, 2.0))

    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 0  # type: ignore[arg-type]

    policy.observe(make_outcome(0, 10.0))
    assert policy.observation_window == ((1, 2.0), (0, 10.0))
    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 1  # type: ignore[arg-type]


def test_sliding_window_ucb_records_failed_outcomes_and_reset_restores_cold_start() -> None:
    policy = SlidingWindowUCBPolicy(alpha=0.5, window_size=3)
    servers = make_servers(2)
    _make_pending_selections(policy, servers, 2)
    policy.observe(make_outcome(0, 3.0, succeeded=False, start_time=8.0, queue_delay=50.0))

    assert policy.estimated_mean_service_times == {0: 3.0}
    policy.reset()

    assert policy.alpha == 0.5
    assert policy.window_size == 3
    assert policy.selection_counts == {}
    assert policy.observation_counts == {}
    assert policy.pending_counts == {}
    assert policy.window_observation_counts == {}
    assert policy.estimated_mean_service_times == {}
    assert policy.observation_window == ()
    assert policy.select_server(Request(0, 0.0), servers, ForbiddenRng()) == 0  # type: ignore[arg-type]
