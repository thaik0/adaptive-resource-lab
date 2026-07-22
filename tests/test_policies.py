import random

import pytest

from adaptive_resource_lab import (
    LeastLoadedPolicy,
    RandomPolicy,
    Request,
    RoundRobinPolicy,
    Server,
    ServerConfig,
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
