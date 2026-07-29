import random
from math import log, sqrt
from types import SimpleNamespace

import pytest

from adaptive_resource_lab import native as native_module
from adaptive_resource_lab import (
    ContextualQueueAwareUCBPolicy,
    EpsilonGreedyPolicy,
    LeastLoadedPolicy,
    MetricsCollector,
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
    WorkloadClass,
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
    request_id: int = 0,
    succeeded: bool = True,
    start_time: float = 0.0,
    queue_delay: float = 0.0,
) -> RequestOutcome:
    return RequestOutcome(
        request_id=request_id,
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


def _contextual_request(request_id: int, workload_class: WorkloadClass) -> Request:
    """Build a request with an explicit categorical workload context."""
    return Request(
        request_id=request_id,
        arrival_time=0.0,
        workload_class=workload_class,
    )


def _warm_contextual_policy(
    policy: ContextualQueueAwareUCBPolicy,
    servers: list[Server],
    workload_class: WorkloadClass,
    service_times: tuple[float, ...],
    *,
    request_id_start: int,
) -> None:
    """Complete one sequence-ordered contextual cold start with known samples."""
    assert len(service_times) == len(servers)
    for index, service_time in enumerate(service_times):
        request_id = request_id_start + index
        assert policy.select_server(
            _contextual_request(request_id, workload_class),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        ) == index
        policy.observe(
            make_outcome(
                servers[index].config.server_id,
                service_time,
                request_id=request_id,
            )
        )


class ExhaustiveReferenceContextualPolicy:
    """Test-only full-scan selector for contextual-policy equivalence tests."""

    _MINIMUM_SERVICE_TIME = 1e-9

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self.selection_counts: dict[tuple[int, WorkloadClass], int] = {}
        self.observation_counts: dict[tuple[int, WorkloadClass], int] = {}
        self.estimated_mean_service_times: dict[tuple[int, WorkloadClass], float] = {}
        self.pending_request_contexts: dict[int, WorkloadClass] = {}

    def select_server(self, request: Request, servers: list[Server]) -> int:
        """Select and update state through the independent exhaustive rule."""
        return self.reference_select_server(request, servers)

    def reference_select_server(self, request: Request, servers: list[Server]) -> int:
        """Apply the original full scan and exact decision formulas.

        This intentionally retains tuple-key state and simple loops rather
        than sharing production helpers.  It is a test oracle, not a second
        production selector.
        """
        workload_class = request.workload_class
        for index, server in enumerate(servers):
            pair = (server.config.server_id, workload_class)
            if self.selection_counts.get(pair, 0) == 0:
                return self._record_selection(index, request, servers)

        unobserved_indexes = [
            index
            for index, server in enumerate(servers)
            if self.observation_counts.get(
                (server.config.server_id, workload_class), 0
            )
            == 0
        ]
        if unobserved_indexes:
            selected_index = min(
                unobserved_indexes,
                key=lambda index: (
                    self.selection_counts.get(
                        (servers[index].config.server_id, workload_class), 0
                    ),
                    index,
                ),
            )
            return self._record_selection(selected_index, request, servers)

        candidates: list[tuple[Server, tuple[int, WorkloadClass], int]] = []
        total_context_observations = 0
        for server in servers:
            pair = (server.config.server_id, workload_class)
            observation_count = self.observation_counts[pair]
            candidates.append((server, pair, observation_count))
            total_context_observations += observation_count

        log_total_context_observations = log(total_context_observations)
        selected_index = 0
        best_predicted_latency = float("inf")
        for index, (server, pair, observation_count) in enumerate(candidates):
            mean_service_time = self.estimated_mean_service_times[pair]
            bonus = self.alpha * sqrt(
                2.0 * log_total_context_observations / observation_count
            )
            optimistic_service_time = max(
                mean_service_time - bonus,
                self._MINIMUM_SERVICE_TIME,
            )
            predicted_latency = (
                server.state.total_requests_in_system + 1
            ) * optimistic_service_time
            if predicted_latency < best_predicted_latency:
                selected_index = index
                best_predicted_latency = predicted_latency

        return self._record_selection(selected_index, request, servers)

    def observe(self, outcome: RequestOutcome) -> None:
        workload_class = self.pending_request_contexts.pop(outcome.request_id)
        pair = (outcome.server_id, workload_class)
        old_count = self.observation_counts.get(pair, 0)
        new_count = old_count + 1
        old_mean = self.estimated_mean_service_times.get(pair, 0.0)
        self.observation_counts[pair] = new_count
        self.estimated_mean_service_times[pair] = old_mean + (
            outcome.service_time - old_mean
        ) / new_count

    def _record_selection(
        self, index: int, request: Request, servers: list[Server]
    ) -> int:
        pair = (servers[index].config.server_id, request.workload_class)
        self.selection_counts[pair] = self.selection_counts.get(pair, 0) + 1
        self.pending_request_contexts[request.request_id] = request.workload_class
        return index


@pytest.mark.parametrize("alpha", (-0.1, float("inf"), float("-inf"), float("nan")))
def test_contextual_queue_aware_ucb_rejects_negative_or_nonfinite_alpha(
    alpha: float,
) -> None:
    with pytest.raises(ValueError, match="alpha"):
        ContextualQueueAwareUCBPolicy(alpha=alpha)


def test_contextual_queue_aware_ucb_accepts_default_and_zero_alpha() -> None:
    default_policy = ContextualQueueAwareUCBPolicy()

    assert default_policy.alpha == 1.0
    assert default_policy.backend == "python"
    assert default_policy.candidate_evaluation_diagnostics is None
    assert ContextualQueueAwareUCBPolicy(alpha=0.0).alpha == 0.0


@pytest.mark.parametrize("backend", ("auto", "cpp", "", 0))
def test_contextual_queue_aware_ucb_rejects_unknown_backends(backend: object) -> None:
    with pytest.raises(ValueError, match="backend"):
        ContextualQueueAwareUCBPolicy(backend=backend)  # type: ignore[arg-type]


def test_contextual_queue_aware_ucb_rejects_explicit_native_without_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("adaptive_resource_lab.policies.NATIVE_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="native Contextual Queue-Aware UCB"):
        ContextualQueueAwareUCBPolicy(backend="native")


def test_native_wrapper_raises_instead_of_silently_falling_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_module, "NATIVE_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="native Contextual Queue-Aware UCB"):
        native_module.native_select_server_index([1.0], [1], [0], 1, 0.0)


@pytest.mark.parametrize("value", (0, 1, "yes", None))
def test_contextual_queue_aware_ucb_requires_boolean_candidate_diagnostics(
    value: object,
) -> None:
    with pytest.raises(TypeError, match="collect_candidate_evaluations"):
        ContextualQueueAwareUCBPolicy(collect_candidate_evaluations=value)  # type: ignore[arg-type]


def test_contextual_queue_aware_ucb_rejects_an_empty_server_collection() -> None:
    with pytest.raises(ValueError, match="empty server collection"):
        ContextualQueueAwareUCBPolicy().select_server(
            _contextual_request(0, WorkloadClass.SMALL), [], random.Random(0)
        )


def test_contextual_queue_aware_ucb_cold_starts_independently_by_workload_class() -> None:
    policy = ContextualQueueAwareUCBPolicy()
    servers = make_servers(3)

    small_selections = [
        policy.select_server(
            _contextual_request(request_id, WorkloadClass.SMALL),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        )
        for request_id in range(3)
    ]
    for request_id, server_id in enumerate(range(3)):
        policy.observe(make_outcome(server_id, 1.0, request_id=request_id))

    medium_selections = [
        policy.select_server(
            _contextual_request(request_id, WorkloadClass.MEDIUM),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        )
        for request_id in range(3, 6)
    ]
    large_selections = [
        policy.select_server(
            _contextual_request(request_id, WorkloadClass.LARGE),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        )
        for request_id in range(6, 9)
    ]

    assert small_selections == [0, 1, 2]
    assert medium_selections == [0, 1, 2]
    assert large_selections == [0, 1, 2]
    assert policy.observation_counts == {
        (0, WorkloadClass.SMALL): 1,
        (1, WorkloadClass.SMALL): 1,
        (2, WorkloadClass.SMALL): 1,
    }
    assert policy.selection_counts == {
        (server_id, workload_class): 1
        for workload_class in WorkloadClass
        for server_id in range(3)
    }
    assert policy.pending_request_contexts == {
        3: WorkloadClass.MEDIUM,
        4: WorkloadClass.MEDIUM,
        5: WorkloadClass.MEDIUM,
        6: WorkloadClass.LARGE,
        7: WorkloadClass.LARGE,
        8: WorkloadClass.LARGE,
    }


def test_contextual_queue_aware_ucb_indexed_storage_supports_ten_arbitrary_server_ids() -> None:
    server_ids = (90, 4, 81, 17, 63, 28, 55, 39, 72, 11)
    servers = [
        Server(ServerConfig(server_id, 1.0, 0.0, 0.0))
        for server_id in server_ids
    ]
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0)

    request_id = 0
    for workload_class in WorkloadClass:
        selections = []
        for _ in server_ids:
            selections.append(
                policy.select_server(
                    _contextual_request(request_id, workload_class),
                    servers,
                    ForbiddenRng(),  # type: ignore[arg-type]
                )
            )
            request_id += 1
        assert selections == list(range(len(server_ids)))
        for index, server_id in enumerate(server_ids):
            policy.observe(
                make_outcome(
                    server_id,
                    1.0 + index / 10,
                    request_id=request_id - len(server_ids) + index,
                )
            )

    expected_keys = {
        (server_id, workload_class)
        for server_id in server_ids
        for workload_class in WorkloadClass
    }
    assert policy._server_ids == server_ids
    assert policy._server_indexes_by_id == {
        server_id: index for index, server_id in enumerate(server_ids)
    }
    assert len(policy._selection_counts) == len(WorkloadClass)
    assert len(policy._observation_counts) == len(WorkloadClass)
    assert all(len(row) == len(server_ids) for row in policy._selection_counts)
    assert policy.selection_counts.keys() == expected_keys
    assert policy.observation_counts.keys() == expected_keys
    assert policy.estimated_mean_service_times.keys() == expected_keys
    assert all(value == 1 for value in policy.selection_counts.values())
    assert all(value == 1 for value in policy.observation_counts.values())

    policy.reset()

    assert policy.selection_counts == {}
    assert policy.observation_counts == {}
    assert policy.select_server(
        _contextual_request(100, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    assert policy._server_ids == server_ids


def test_contextual_queue_aware_ucb_uses_deterministic_pending_feedback_fallback() -> None:
    policy = ContextualQueueAwareUCBPolicy()
    servers = make_servers(3)

    selections = [
        policy.select_server(
            _contextual_request(request_id, WorkloadClass.SMALL),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        )
        for request_id in range(5)
    ]

    assert selections == [0, 1, 2, 0, 1]
    assert policy.selection_counts == {
        (0, WorkloadClass.SMALL): 2,
        (1, WorkloadClass.SMALL): 2,
        (2, WorkloadClass.SMALL): 1,
    }
    assert policy.observation_counts == {}


def test_contextual_queue_aware_ucb_saves_and_clears_pending_request_contexts() -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=0.5)
    servers = make_servers(2)
    request = _contextual_request(11, WorkloadClass.LARGE)

    assert policy.select_server(request, servers, ForbiddenRng()) == 0  # type: ignore[arg-type]
    assert policy.pending_request_contexts == {11: WorkloadClass.LARGE}
    with pytest.raises(ValueError, match="duplicate pending request ID"):
        policy.select_server(request, servers, ForbiddenRng())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown request ID"):
        policy.observe(make_outcome(0, 1.0, request_id=12))

    policy.observe(make_outcome(0, 2.0, request_id=11))
    assert policy.pending_request_contexts == {}
    assert policy.observation_counts == {(0, WorkloadClass.LARGE): 1}

    policy.reset()

    assert policy.alpha == 0.5
    assert policy.pending_request_contexts == {}
    assert policy.selection_counts == {}
    assert policy.observation_counts == {}
    assert policy.estimated_mean_service_times == {}
    assert policy.select_server(
        _contextual_request(13, WorkloadClass.LARGE),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0


def test_contextual_queue_aware_ucb_updates_independent_running_means() -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    servers = make_servers(3)
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.SMALL,
        (1.0, 5.0, 6.0),
        request_id_start=0,
    )
    assert policy.select_server(
        _contextual_request(3, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    policy.observe(
        make_outcome(
            0,
            3.0,
            request_id=3,
            succeeded=False,
            start_time=20.0,
            queue_delay=50.0,
        )
    )
    assert policy.select_server(
        _contextual_request(4, WorkloadClass.LARGE),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    policy.observe(make_outcome(0, 9.0, request_id=4, queue_delay=100.0))
    assert policy.select_server(
        _contextual_request(5, WorkloadClass.MEDIUM),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    policy.observe(make_outcome(0, 4.0, request_id=5, start_time=5.0))

    selection_counts = policy.selection_counts
    observation_counts = policy.observation_counts
    estimates = policy.estimated_mean_service_times
    selection_counts[(0, WorkloadClass.SMALL)] = 100
    observation_counts[(0, WorkloadClass.SMALL)] = 100
    estimates[(0, WorkloadClass.SMALL)] = 100.0

    assert policy.selection_counts[(0, WorkloadClass.SMALL)] == 2
    assert policy.observation_counts == {
        (0, WorkloadClass.SMALL): 2,
        (1, WorkloadClass.SMALL): 1,
        (2, WorkloadClass.SMALL): 1,
        (0, WorkloadClass.LARGE): 1,
        (0, WorkloadClass.MEDIUM): 1,
    }
    assert policy.estimated_mean_service_times == {
        (0, WorkloadClass.SMALL): 2.0,
        (1, WorkloadClass.SMALL): 5.0,
        (2, WorkloadClass.SMALL): 6.0,
        (0, WorkloadClass.LARGE): 9.0,
        (0, WorkloadClass.MEDIUM): 4.0,
    }


def test_contextual_queue_aware_ucb_uses_the_current_context_for_ucb_scores() -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    servers = make_servers(3)
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.SMALL,
        (1.0, 2.0, 3.0),
        request_id_start=0,
    )
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.LARGE,
        (3.0, 2.0, 1.0),
        request_id_start=10,
    )

    assert policy.select_server(
        _contextual_request(20, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    assert policy.select_server(
        _contextual_request(21, WorkloadClass.LARGE),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 2


def test_contextual_queue_aware_ucb_uncertainty_uses_only_current_context() -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=0.6)
    servers = make_servers(3)
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.SMALL,
        (1.0, 1.8, 20.0),
        request_id_start=0,
    )
    servers[1].state.queued_requests = 100
    servers[2].state.queued_requests = 100
    for request_id in range(3, 12):
        assert policy.select_server(
            _contextual_request(request_id, WorkloadClass.SMALL),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        ) == 0
        policy.observe(make_outcome(0, 1.0, request_id=request_id))
    servers[1].state.queued_requests = 0
    servers[2].state.queued_requests = 0

    total_small_observations = sum(
        policy.observation_counts[(server_id, WorkloadClass.SMALL)]
        for server_id in range(3)
    )
    optimistic_before = policy._optimistic_service_time(
        1, WorkloadClass.SMALL, total_small_observations
    )
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.LARGE,
        (4.0, 4.0, 4.0),
        request_id_start=20,
    )
    optimistic_after = policy._optimistic_service_time(
        1, WorkloadClass.SMALL, total_small_observations
    )

    assert optimistic_before == optimistic_after
    assert policy.select_server(
        _contextual_request(30, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 1


def test_contextual_queue_aware_ucb_uses_contextual_speed_and_visible_queue_load() -> None:
    specialist_policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    specialist_servers = make_servers(2)
    _warm_contextual_policy(
        specialist_policy,
        specialist_servers,
        WorkloadClass.LARGE,
        (0.8, 1.2),
        request_id_start=0,
    )
    assert specialist_policy.select_server(
        _contextual_request(2, WorkloadClass.LARGE),
        specialist_servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    specialist_servers[0].state.active_requests = 1
    specialist_servers[0].state.queued_requests = 4
    assert specialist_policy.select_server(
        _contextual_request(3, WorkloadClass.LARGE),
        specialist_servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 1

    equal_policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    equal_servers = make_servers(2)
    _warm_contextual_policy(
        equal_policy,
        equal_servers,
        WorkloadClass.SMALL,
        (1.0, 1.0),
        request_id_start=10,
    )
    assert equal_policy.select_server(
        _contextual_request(12, WorkloadClass.SMALL),
        equal_servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    equal_servers[0].state.active_requests = 1
    assert equal_policy.select_server(
        _contextual_request(13, WorkloadClass.SMALL),
        equal_servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 1


def test_contextual_queue_aware_ucb_breaks_exact_score_ties_by_server_sequence() -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    servers = make_servers(3)
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.SMALL,
        (1.0, 1.0, 2.0),
        request_id_start=0,
    )

    assert policy.select_server(
        _contextual_request(3, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0


def test_contextual_queue_aware_ucb_preserves_near_ties_against_reference() -> None:
    """A numerically close lower score must still beat an earlier server."""
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    reference = ExhaustiveReferenceContextualPolicy(alpha=0.0)
    servers = make_servers(3)
    request = _contextual_request(100, WorkloadClass.MEDIUM)
    workload_index = policy._workload_index(request.workload_class)
    policy._initialize_contextual_storage(servers)

    for index, server in enumerate(servers):
        server_id = server.config.server_id
        pair = (server_id, request.workload_class)
        mean_service_time = (1.0, 1.0 - 1e-12, 2.0)[index]
        policy._selection_counts[workload_index][index] = 1
        policy._observation_counts[workload_index][index] = 1
        policy._estimated_mean_service_times[workload_index][index] = (
            mean_service_time
        )
        reference.selection_counts[pair] = 1
        reference.observation_counts[pair] = 1
        reference.estimated_mean_service_times[pair] = mean_service_time

    expected_index = reference.reference_select_server(request, servers)

    assert expected_index == 1
    assert policy.select_server(request, servers, ForbiddenRng()) == expected_index  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("workload_class", "alpha", "counts", "means", "loads"),
    (
        (WorkloadClass.SMALL, 0.0, (1, 1, 1), (1.0, 2.0, 3.0), (0, 0, 0)),
        (WorkloadClass.MEDIUM, 1.0, (4, 1, 2), (2.0, 3.0, 1.5), (0, 3, 1)),
        (WorkloadClass.LARGE, 1.0, (2, 6, 3), (1.0, 1.0, 4.0), (2, 0, 1)),
        (WorkloadClass.LARGE, 0.0, (3, 3, 3), (1.0, 1.0, 5.0), (0, 0, 0)),
    ),
)
def test_contextual_queue_aware_ucb_matches_tuple_key_reference_normal_path(
    workload_class: WorkloadClass,
    alpha: float,
    counts: tuple[int, int, int],
    means: tuple[float, float, float],
    loads: tuple[int, int, int],
) -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=alpha)
    servers = make_servers(3)
    request = _contextual_request(100, workload_class)
    reference = ExhaustiveReferenceContextualPolicy(alpha)
    policy._initialize_contextual_storage(servers)
    workload_index = policy._workload_index(workload_class)

    for index, server in enumerate(servers):
        pair = (server.config.server_id, workload_class)
        policy._selection_counts[workload_index][index] = 1
        policy._observation_counts[workload_index][index] = counts[index]
        policy._estimated_mean_service_times[workload_index][index] = means[index]
        reference.selection_counts[pair] = 1
        reference.observation_counts[pair] = counts[index]
        reference.estimated_mean_service_times[pair] = means[index]
        server.state.queued_requests = loads[index]

    expected_index = reference.select_server(request, servers)

    assert (
        policy.select_server(request, servers, ForbiddenRng()) == expected_index
    )  # type: ignore[arg-type]
    assert policy.selection_counts[
        (servers[expected_index].config.server_id, workload_class)
    ] == 2
    assert policy.pending_request_contexts == {100: workload_class}


@pytest.mark.parametrize("server_count", (3, 10, 30, 100))
@pytest.mark.parametrize("alpha", (0.0, 0.6, 1.0, 100.0))
def test_contextual_queue_aware_ucb_matches_exhaustive_reference_generated_states(
    server_count: int, alpha: float
) -> None:
    """Exercise normal-path equivalence across arbitrary deterministic states."""
    state_rng = random.Random(10_000 * server_count + int(alpha * 10))

    for case in range(16):
        server_ids = tuple(state_rng.sample(range(10_000, 100_000), server_count))
        servers = [
            SimpleNamespace(
                config=SimpleNamespace(server_id=server_id),
                state=SimpleNamespace(
                    total_requests_in_system=state_rng.randrange(0, 40)
                ),
            )
            for server_id in server_ids
        ]
        workload_class = tuple(WorkloadClass)[case % len(WorkloadClass)]
        request = _contextual_request(100_000 + case, workload_class)
        policy = ContextualQueueAwareUCBPolicy(
            alpha=alpha, collect_candidate_evaluations=True
        )
        reference = ExhaustiveReferenceContextualPolicy(alpha)
        policy._initialize_contextual_storage(servers)

        for server_index, server_id in enumerate(server_ids):
            for workload_index, candidate_workload_class in enumerate(WorkloadClass):
                pair = (server_id, candidate_workload_class)
                selection_count = state_rng.randrange(1, 10)
                observation_count = state_rng.randrange(1, 80)
                # Deliberately use a broad range to include weak servers and
                # near ties, while alpha=100 exercises the 1e-9 floor.
                mean_service_time = 0.25 + state_rng.randrange(0, 400) / 100
                policy._selection_counts[workload_index][server_index] = (
                    selection_count
                )
                policy._observation_counts[workload_index][server_index] = (
                    observation_count
                )
                policy._estimated_mean_service_times[workload_index][server_index] = (
                    mean_service_time
                )
                reference.selection_counts[pair] = selection_count
                reference.observation_counts[pair] = observation_count
                reference.estimated_mean_service_times[pair] = mean_service_time

        expected_index = reference.reference_select_server(request, servers)
        selected_index = policy.select_server(request, servers, ForbiddenRng())

        assert selected_index == expected_index  # type: ignore[arg-type]
        assert policy.selection_counts == reference.selection_counts
        assert policy.observation_counts == reference.observation_counts
        assert policy.estimated_mean_service_times == reference.estimated_mean_service_times
        assert policy.pending_request_contexts == reference.pending_request_contexts
        assert policy.candidate_evaluation_diagnostics is not None
        assert policy.candidate_evaluation_diagnostics.normal_path_selections == 1
        assert policy.candidate_evaluation_diagnostics.total_candidate_evaluations == (
            server_count
        )
        assert policy.candidate_evaluation_diagnostics.mean_candidate_evaluations == (
            float(server_count)
        )
        assert policy.candidate_evaluation_diagnostics.p95_candidate_evaluations == (
            server_count
        )
        assert policy.candidate_evaluation_diagnostics.max_candidate_evaluations == (
            server_count
        )


def test_contextual_queue_aware_ucb_candidate_diagnostics_exclude_cold_start() -> None:
    policy = ContextualQueueAwareUCBPolicy(
        alpha=0.0, collect_candidate_evaluations=True
    )
    servers = make_servers(3)
    _warm_contextual_policy(
        policy,
        servers,
        WorkloadClass.SMALL,
        (1.0, 1.0, 1.0),
        request_id_start=0,
    )

    assert policy.candidate_evaluation_diagnostics is not None
    assert policy.candidate_evaluation_diagnostics.normal_path_selections == 0
    assert policy.select_server(
        _contextual_request(3, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0
    assert policy.candidate_evaluation_diagnostics is not None
    assert policy.candidate_evaluation_diagnostics.normal_path_selections == 1
    assert policy.candidate_evaluation_diagnostics.total_candidate_evaluations == 3
    assert policy.candidate_evaluation_diagnostics.mean_candidate_evaluations == 3.0
    assert policy.candidate_evaluation_diagnostics.p95_candidate_evaluations == 3
    assert policy.candidate_evaluation_diagnostics.max_candidate_evaluations == 3

    policy.reset()

    assert policy.candidate_evaluation_diagnostics is not None
    assert policy.candidate_evaluation_diagnostics.normal_path_selections == 0


@pytest.mark.parametrize("alpha", (0.0, 0.6, 1.0))
@pytest.mark.parametrize("server_ids", ((0, 1, 2), (20, 10, 30)))
def test_contextual_queue_aware_ucb_matches_tuple_key_reference_over_trajectories(
    alpha: float, server_ids: tuple[int, int, int]
) -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=alpha)
    reference = ExhaustiveReferenceContextualPolicy(alpha)
    servers = [
        SimpleNamespace(
            config=SimpleNamespace(server_id=server_id),
            state=SimpleNamespace(total_requests_in_system=0),
        )
        for server_id in server_ids
    ]
    workload_classes = (
        WorkloadClass.SMALL,
        WorkloadClass.MEDIUM,
        WorkloadClass.LARGE,
        WorkloadClass.SMALL,
        WorkloadClass.LARGE,
        WorkloadClass.MEDIUM,
    )
    pending_outcomes: list[RequestOutcome] = []

    for request_id in range(30):
        if request_id % 3 == 2 and pending_outcomes:
            outcome = pending_outcomes.pop(0)
            policy.observe(outcome)
            reference.observe(outcome)
        if request_id % 5 == 4 and pending_outcomes:
            outcome = pending_outcomes.pop()
            policy.observe(outcome)
            reference.observe(outcome)

        for index, server in enumerate(servers):
            server.state.total_requests_in_system = (request_id + 2 * index) % 4
        request = _contextual_request(
            request_id, workload_classes[request_id % len(workload_classes)]
        )

        expected_index = reference.select_server(request, servers)
        assert (
            policy.select_server(request, servers, ForbiddenRng()) == expected_index
        )  # type: ignore[arg-type]
        pending_outcomes.append(
            make_outcome(
                server_ids[expected_index],
                0.5 + ((3 * request_id + expected_index) % 7) / 10,
                request_id=request_id,
            )
        )
        assert policy.selection_counts == reference.selection_counts
        assert policy.observation_counts == reference.observation_counts
        assert (
            policy.estimated_mean_service_times
            == reference.estimated_mean_service_times
        )
        assert policy.pending_request_contexts == reference.pending_request_contexts

    while pending_outcomes:
        outcome = pending_outcomes.pop()
        policy.observe(outcome)
        reference.observe(outcome)

    assert policy.selection_counts == reference.selection_counts
    assert policy.observation_counts == reference.observation_counts
    assert policy.estimated_mean_service_times == reference.estimated_mean_service_times
    assert policy.pending_request_contexts == reference.pending_request_contexts

    policy.reset()
    reference.reset()
    assert policy.selection_counts == reference.selection_counts
    assert policy.observation_counts == reference.observation_counts
    assert policy.estimated_mean_service_times == reference.estimated_mean_service_times
    assert policy.pending_request_contexts == reference.pending_request_contexts


def test_contextual_queue_aware_ucb_needs_only_server_id_and_visible_queue_state() -> None:
    policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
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
    for request_id in range(2):
        assert policy.select_server(
            _contextual_request(request_id, WorkloadClass.SMALL),
            servers,
            ForbiddenRng(),  # type: ignore[arg-type]
        ) == request_id
        policy.observe(
            make_outcome(
                servers[request_id].config.server_id,
                (0.8, 1.2)[request_id],
                request_id=request_id,
            )
        )

    assert policy.select_server(
        _contextual_request(2, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 1
    servers[0].state.total_requests_in_system = 0
    servers[1].state.total_requests_in_system = 5
    assert policy.select_server(
        _contextual_request(3, WorkloadClass.SMALL),
        servers,
        ForbiddenRng(),  # type: ignore[arg-type]
    ) == 0


class RecordingContextualQueueAwareUCBPolicy(ContextualQueueAwareUCBPolicy):
    """Expose completion feedback visible at real contextual decisions."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__(alpha=alpha)
        self.observations_before_selection: list[
            dict[tuple[int, WorkloadClass], int]
        ] = []

    def select_server(
        self,
        request: Request,
        servers: list[Server],
        rng: random.Random,
    ) -> int:
        self.observations_before_selection.append(self.observation_counts)
        return super().select_server(request, servers, rng)


def test_contextual_queue_aware_ucb_integrates_delayed_feedback_with_simulator() -> None:
    seed = 36
    expected_rng = random.Random(seed)
    first_service_time = expected_rng.expovariate(1.0)
    expected_rng.random()
    policy = RecordingContextualQueueAwareUCBPolicy(alpha=0.0)
    configs = [
        ServerConfig(0, 1.0, 0.5, 0.0),
        ServerConfig(1, 100.0, 0.5, 0.0),
    ]
    requests = [
        _contextual_request(0, WorkloadClass.SMALL),
        _contextual_request(1, WorkloadClass.SMALL),
        Request(
            request_id=2,
            arrival_time=first_service_time,
            workload_class=WorkloadClass.LARGE,
        ),
    ]

    collector = MetricsCollector()
    outcomes = Simulator(configs, policy, seed=seed).run(
        requests, metrics_collector=collector
    )
    repeated_policy = ContextualQueueAwareUCBPolicy(alpha=0.0)
    repeated_outcomes = Simulator(configs, repeated_policy, seed=seed).run(requests)

    assert [outcome.request_id for outcome in outcomes] == [0, 1, 2]
    assert [outcome.server_id for outcome in outcomes] == [0, 1, 0]
    assert policy.observations_before_selection == [
        {},
        {},
        {(0, WorkloadClass.SMALL): 1},
    ]
    assert policy.observation_counts == {
        (0, WorkloadClass.SMALL): 1,
        (1, WorkloadClass.SMALL): 1,
        (0, WorkloadClass.LARGE): 1,
    }
    assert policy.pending_request_contexts == {}
    assert collector.summary().total_requests == 3
    assert outcomes == repeated_outcomes
    assert policy.observation_counts == repeated_policy.observation_counts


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
