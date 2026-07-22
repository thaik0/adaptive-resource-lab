from __future__ import annotations

import random
from collections.abc import Sequence

import pytest

from adaptive_resource_lab import (
    LeastLoadedPolicy,
    RandomPolicy,
    Request,
    RoundRobinPolicy,
    Server,
    ServerConfig,
    Simulator,
)


def make_config(server_id: int) -> ServerConfig:
    return ServerConfig(
        server_id=server_id,
        mean_service_time=1.0,
        cost_per_request=0.5,
        failure_probability=0.0,
    )


def test_requests_are_processed_in_ascending_arrival_time_order() -> None:
    simulator = Simulator([make_config(0)], RoundRobinPolicy(), seed=21)
    requests = [
        Request(request_id=3, arrival_time=3.0),
        Request(request_id=1, arrival_time=1.0),
        Request(request_id=2, arrival_time=2.0),
    ]

    outcomes = simulator.run(requests)

    assert [outcome.request_id for outcome in outcomes] == [1, 2, 3]


def test_equal_arrival_times_preserve_their_input_order() -> None:
    simulator = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=22)
    requests = [
        Request(request_id=8, arrival_time=1.0),
        Request(request_id=7, arrival_time=1.0),
    ]

    outcomes = simulator.run(requests)

    assert [outcome.request_id for outcome in outcomes] == [8, 7]
    assert [outcome.server_id for outcome in outcomes] == [0, 1]


def test_empty_and_duplicate_server_ids_are_rejected() -> None:
    empty_simulator = Simulator([], RoundRobinPolicy(), seed=23)
    duplicate_simulator = Simulator(
        [make_config(0), make_config(0)], RoundRobinPolicy(), seed=23
    )

    with pytest.raises(ValueError, match="at least one server"):
        empty_simulator.run([])
    with pytest.raises(ValueError, match="unique server IDs"):
        duplicate_simulator.run([])


def test_duplicate_request_ids_are_rejected() -> None:
    simulator = Simulator([make_config(0)], RoundRobinPolicy(), seed=24)

    with pytest.raises(ValueError, match="unique request IDs"):
        simulator.run(
            [
                Request(request_id=1, arrival_time=0.0),
                Request(request_id=1, arrival_time=1.0),
            ]
        )


class InvalidIndexPolicy:
    def select_server(self, request: Request, servers: list[Server], rng: object) -> int:
        return len(servers)


class QueueStateRecordingPolicy:
    """Record the queue state visible at each routing decision."""

    def __init__(self) -> None:
        self.observations: list[tuple[tuple[int, int], ...]] = []

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        self.observations.append(
            tuple(
                (server.state.active_requests, server.state.queued_requests)
                for server in servers
            )
        )
        return 0


class InitialBurstThenLeastLoadedPolicy:
    """Send a small initial burst to server zero, then delegate by load."""

    def __init__(self) -> None:
        self._initial_assignments = 0
        self._least_loaded = LeastLoadedPolicy()

    def reset(self) -> None:
        self._initial_assignments = 0

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        if self._initial_assignments < 3:
            self._initial_assignments += 1
            return 0
        return self._least_loaded.select_server(request, servers, rng)


def test_invalid_policy_returned_index_is_rejected() -> None:
    simulator = Simulator([make_config(0)], InvalidIndexPolicy(), seed=25)

    with pytest.raises(ValueError, match="invalid server index"):
        simulator.run([Request(request_id=1, arrival_time=0.0)])


def test_policies_observe_all_server_queues_refreshed_at_each_arrival() -> None:
    seed = 32
    first_completion_time = random.Random(seed).expovariate(1.0)
    policy = QueueStateRecordingPolicy()
    simulator = Simulator([make_config(0), make_config(1)], policy, seed=seed)

    simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=first_completion_time / 2),
            Request(request_id=2, arrival_time=first_completion_time),
        ]
    )

    assert policy.observations == [
        ((0, 0), (0, 0)),
        ((1, 0), (0, 0)),
        ((1, 0), (0, 0)),
    ]


def test_simulator_keeps_queue_states_independent_across_servers() -> None:
    simulator = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=33)

    simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=0.0),
            Request(request_id=2, arrival_time=0.0),
        ]
    )

    assert (
        simulator.servers[0].state.active_requests,
        simulator.servers[0].state.queued_requests,
    ) == (1, 1)
    assert (
        simulator.servers[1].state.active_requests,
        simulator.servers[1].state.queued_requests,
    ) == (1, 0)


def test_least_loaded_policy_routes_after_a_burst_to_the_less_loaded_server() -> None:
    simulator = Simulator(
        [make_config(0), make_config(1)], InitialBurstThenLeastLoadedPolicy(), seed=34
    )

    outcomes = simulator.run(
        [Request(request_id=index, arrival_time=0.0) for index in range(4)]
    )

    assert [outcome.server_id for outcome in outcomes] == [0, 0, 0, 1]
    assert simulator.servers[0].state.total_requests_in_system == 3
    assert simulator.servers[1].state.total_requests_in_system == 1


def test_identical_seeds_produce_identical_full_outcome_lists() -> None:
    configs = [make_config(0), make_config(1)]
    requests = [Request(request_id=index, arrival_time=index / 2) for index in range(5)]

    first = Simulator(configs, RandomPolicy(), seed=26).run(requests)
    second = Simulator(configs, RandomPolicy(), seed=26).run(requests)

    assert first == second


def test_different_seeds_can_produce_different_results() -> None:
    requests = [Request(request_id=0, arrival_time=0.0)]

    first = Simulator([make_config(0)], RoundRobinPolicy(), seed=27).run(requests)
    second = Simulator([make_config(0)], RoundRobinPolicy(), seed=28).run(requests)

    assert first != second


def test_servers_maintain_independent_availability_times() -> None:
    simulator = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=29)
    outcomes = simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=0.0),
            Request(request_id=2, arrival_time=0.0),
        ]
    )

    first, second, third = outcomes
    assert first.server_id == 0
    assert second.server_id == 1
    assert second.start_time == 0.0
    assert third.server_id == 0
    assert third.start_time == pytest.approx(first.completion_time)


def test_reusing_a_simulator_resets_servers_rng_and_round_robin_policy() -> None:
    simulator = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=30)
    requests = [
        Request(request_id=0, arrival_time=0.0),
        Request(request_id=1, arrival_time=0.0),
        Request(request_id=2, arrival_time=2.0),
    ]

    first = simulator.run(requests)
    second = simulator.run(requests)

    assert second == first
    assert [outcome.server_id for outcome in second] == [0, 1, 0]


def test_reusing_a_simulator_clears_queue_state_before_the_next_run() -> None:
    simulator = Simulator([make_config(0)], RoundRobinPolicy(), seed=35)
    simulator.run([Request(request_id=0, arrival_time=0.0)])

    assert simulator.servers[0].state.total_requests_in_system == 1

    simulator.run([])

    assert simulator.servers[0].state.total_requests_in_system == 0


def test_server_inputs_are_copied_as_configuration_not_mutated() -> None:
    source_server = Server(make_config(0))
    simulator = Simulator([source_server], RoundRobinPolicy(), seed=31)

    simulator.run([Request(request_id=0, arrival_time=0.0)])

    assert source_server.next_available_time == 0.0
    assert source_server.state.completed_requests == 0
