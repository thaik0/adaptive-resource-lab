from __future__ import annotations

from heapq import heappop, heappush
import random
from collections.abc import Sequence

import pytest
import adaptive_resource_lab.simulator as simulator_module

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
    ServiceTimeChange,
    Simulator,
    UCBPolicy,
    WorkloadClass,
    WorkloadServiceProfile,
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


class CompletionRecordingPolicy:
    """Alternate servers while recording delayed completion feedback."""

    def __init__(self) -> None:
        self._next_index = 0
        self.observed_request_ids: list[int] = []
        self.observed_before_selection: list[tuple[int, ...]] = []

    def reset(self) -> None:
        self._next_index = 0
        self.observed_request_ids.clear()
        self.observed_before_selection.clear()

    def observe(self, outcome: RequestOutcome) -> None:
        self.observed_request_ids.append(outcome.request_id)

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        self.observed_before_selection.append(tuple(self.observed_request_ids))
        selected_index = self._next_index % len(servers)
        self._next_index += 1
        return selected_index


class ChangeUnawarePolicy:
    """Accept normal completion feedback but fail on direct change notification."""

    def __init__(self) -> None:
        self.observed_request_ids: list[int] = []

    def apply_service_time_change(self, new_mean_service_time: float) -> None:
        raise AssertionError("policies must not receive service-time changes directly")

    def observe(self, outcome: RequestOutcome) -> None:
        self.observed_request_ids.append(outcome.request_id)

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        return 0


class RecordingUCBPolicy(UCBPolicy):
    """Capture UCB's completed feedback visible at each selection."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__(alpha=alpha)
        self.observations_before_selection: list[dict[int, int]] = []

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        self.observations_before_selection.append(self.observation_counts)
        return super().select_server(request, servers, rng)


class FixedServiceRandom:
    """Minimal deterministic RNG for completion-event timing tests."""

    def __init__(self, seed: int | None = None, *, service_time: float = 5.0) -> None:
        self.service_time = service_time

    def expovariate(self, rate: float) -> float:
        return self.service_time

    def random(self) -> float:
        return 0.5


def _run_refresh_all_reference(
    simulator: Simulator,
    requests: Sequence[Request],
    metrics_collector: MetricsCollector,
) -> list[RequestOutcome]:
    """Execute the pre-Phase-III all-server-refresh lifecycle for comparison."""
    simulator._validate_servers()
    simulator._validate_request_ids(requests)
    simulator._reset_for_run()

    outcomes: list[RequestOutcome] = []
    pending_feedback: list[tuple[float, int, RequestOutcome]] = []
    feedback_sequence = 0
    for request in sorted(requests, key=lambda item: item.arrival_time):
        while pending_feedback and pending_feedback[0][0] <= request.arrival_time:
            _, _, completed_outcome = heappop(pending_feedback)
            simulator._observe(completed_outcome)

        simulator._apply_pending_service_time_changes(request.arrival_time)
        for server in simulator.servers:
            server.refresh_state(request.arrival_time)
        server_index = simulator.policy.select_server(
            request, simulator.servers, simulator._rng
        )
        outcome = simulator.servers[server_index].process(
            request, simulator._rng, state_is_current=True
        )
        metrics_collector.record(outcome)
        outcomes.append(outcome)
        heappush(
            pending_feedback,
            (outcome.completion_time, feedback_sequence, outcome),
        )
        feedback_sequence += 1

    while pending_feedback:
        _, _, completed_outcome = heappop(pending_feedback)
        simulator._observe(completed_outcome)
    return outcomes


def test_invalid_policy_returned_index_is_rejected() -> None:
    simulator = Simulator([make_config(0)], InvalidIndexPolicy(), seed=25)

    with pytest.raises(ValueError, match="invalid server index"):
        simulator.run([Request(request_id=1, arrival_time=0.0)])


def test_policies_observe_all_server_queues_current_at_each_arrival() -> None:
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


def test_simulator_uses_completion_events_without_calling_refresh_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event-driven path owns completion visibility without polling."""
    seed = 52
    first_completion_time = random.Random(seed).expovariate(1.0)
    completed_server_ids: list[int] = []
    original_complete_one = Server.complete_one

    def fail_refresh_state(server: Server, current_time: float) -> None:
        raise AssertionError("Simulator.run must not call Server.refresh_state")

    def record_complete_one(server: Server) -> None:
        completed_server_ids.append(server.config.server_id)
        original_complete_one(server)

    monkeypatch.setattr(Server, "refresh_state", fail_refresh_state)
    monkeypatch.setattr(Server, "complete_one", record_complete_one)
    simulator = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=seed)

    simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=first_completion_time),
        ]
    )

    assert completed_server_ids == [0]


@pytest.mark.parametrize(
    ("service_time", "expected_state"),
    [
        (2.0, (0, 0)),
        (5.0, (0, 0)),
        (6.0, (1, 0)),
    ],
    ids=("before-arrival", "at-arrival", "after-arrival"),
)
def test_completion_events_respect_arrival_visibility_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    service_time: float,
    expected_state: tuple[int, int],
) -> None:
    monkeypatch.setattr(
        simulator_module.random,
        "Random",
        lambda seed: FixedServiceRandom(seed, service_time=service_time),
    )
    policy = QueueStateRecordingPolicy()
    simulator = Simulator([make_config(0)], policy, seed=1)

    simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=5.0),
        ]
    )

    assert policy.observations == [((0, 0),), (expected_state,)]


def test_multiple_equal_time_completion_events_are_stable_and_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        simulator_module.random,
        "Random",
        FixedServiceRandom,
    )
    completed_server_ids: list[int] = []
    original_complete_one = Server.complete_one

    def record_complete_one(server: Server) -> None:
        completed_server_ids.append(server.config.server_id)
        original_complete_one(server)

    monkeypatch.setattr(Server, "complete_one", record_complete_one)
    simulator = Simulator([make_config(0), make_config(1)], RoundRobinPolicy(), seed=1)

    outcomes = simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=0.0),
            Request(request_id=2, arrival_time=5.0),
        ]
    )

    assert [outcome.server_id for outcome in outcomes] == [0, 1, 0]
    assert completed_server_ids == [0, 1]


def test_multiple_completions_on_one_server_are_all_visible_at_an_arrival(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        simulator_module.random,
        "Random",
        FixedServiceRandom,
    )
    policy = QueueStateRecordingPolicy()
    simulator = Simulator([make_config(0)], policy, seed=1)

    simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=0.0),
            Request(request_id=2, arrival_time=10.0),
        ]
    )

    assert policy.observations == [((0, 0),), ((1, 0),), ((0, 0),)]


def test_long_queue_completion_events_restore_capacity_one_visible_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(simulator_module.random, "Random", FixedServiceRandom)
    policy = QueueStateRecordingPolicy()
    simulator = Simulator([make_config(0)], policy, seed=1)

    simulator.run(
        [
            *(Request(request_id=index, arrival_time=0.0) for index in range(4)),
            Request(request_id=4, arrival_time=20.0),
        ]
    )

    assert policy.observations == [
        ((0, 0),),
        ((1, 0),),
        ((1, 1),),
        ((1, 2),),
        ((0, 0),),
    ]


def test_empty_completion_event_heap_needs_no_special_handling() -> None:
    policy = QueueStateRecordingPolicy()
    Simulator([make_config(0)], policy, seed=1).run(
        [Request(request_id=0, arrival_time=0.0)]
    )

    assert policy.observations == [((0, 0),)]


def test_final_pending_completion_events_do_not_advance_server_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(simulator_module.random, "Random", FixedServiceRandom)
    simulator = Simulator([make_config(0)], RoundRobinPolicy(), seed=1)

    simulator.run([Request(request_id=0, arrival_time=0.0)])

    # Feedback still flushes after the workload, but the legacy run contract
    # leaves queue visibility at the final routing time.
    assert simulator.servers[0].state.total_requests_in_system == 1


@pytest.mark.parametrize(
    "policy_factory",
    [
        pytest.param(RandomPolicy, id="random"),
        pytest.param(RoundRobinPolicy, id="round-robin"),
        pytest.param(LeastLoadedPolicy, id="least-loaded"),
        pytest.param(lambda: UCBPolicy(alpha=0.5), id="ucb"),
        pytest.param(lambda: QueueAwareUCBPolicy(alpha=0.5), id="queue-aware-ucb"),
        pytest.param(
            lambda: ContextualQueueAwareUCBPolicy(alpha=0.5),
            id="contextual-queue-aware-ucb",
        ),
    ],
)
def test_event_driven_execution_matches_refresh_all_reference(
    policy_factory: object,
) -> None:
    """Lock observable behavior to the Phase-II all-server-refresh model."""
    configs = [
        ServerConfig(0, 0.7, 0.2, 0.0),
        ServerConfig(1, 1.1, 0.3, 0.0),
        ServerConfig(2, 1.5, 0.4, 0.0),
    ]
    requests = [
        Request(
            request_id=index,
            arrival_time=arrival_time,
            workload_class=(
                WorkloadClass.SMALL,
                WorkloadClass.MEDIUM,
                WorkloadClass.LARGE,
            )[index % 3],
        )
        for index, arrival_time in enumerate(
            (0.0, 0.0, 0.25, 0.75, 1.0, 1.0, 1.75, 2.5, 3.0, 4.0)
        )
    ]
    event_policy = policy_factory()  # type: ignore[operator]
    reference_policy = policy_factory()  # type: ignore[operator]
    event_metrics = MetricsCollector()
    reference_metrics = MetricsCollector()
    service_time_changes = [
        ServiceTimeChange(time=1.0, server_id=1, new_mean_service_time=0.4)
    ]
    event_simulator = Simulator(
        configs,
        event_policy,
        seed=59,
        service_time_changes=service_time_changes,
    )
    reference_simulator = Simulator(
        configs,
        reference_policy,
        seed=59,
        service_time_changes=service_time_changes,
    )

    event_outcomes = event_simulator.run(requests, metrics_collector=event_metrics)
    reference_outcomes = _run_refresh_all_reference(
        reference_simulator, requests, reference_metrics
    )

    assert event_outcomes == reference_outcomes
    assert event_metrics.summary() == reference_metrics.summary()
    assert [server.state for server in event_simulator.servers] == [
        server.state for server in reference_simulator.servers
    ]
    assert [server.next_available_time for server in event_simulator.servers] == [
        server.next_available_time for server in reference_simulator.servers
    ]
    assert event_policy.__dict__ == reference_policy.__dict__


def test_policy_feedback_arrives_at_or_before_the_next_request_arrival() -> None:
    seed = 36
    expected_rng = random.Random(seed)
    first_completion_time = expected_rng.expovariate(1.0)
    expected_rng.random()
    policy = CompletionRecordingPolicy()
    simulator = Simulator([make_config(0), make_config(1)], policy, seed=seed)

    outcomes = simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=first_completion_time),
        ]
    )

    assert [outcome.request_id for outcome in outcomes] == [0, 1]
    assert policy.observed_before_selection == [(), (0,)]
    assert policy.observed_request_ids == [0, 1]


def test_remaining_policy_feedback_is_flushed_in_completion_time_order() -> None:
    policy = CompletionRecordingPolicy()
    simulator = Simulator([make_config(0), make_config(1)], policy, seed=0)

    outcomes = simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=0.0),
        ]
    )

    assert outcomes[1].completion_time < outcomes[0].completion_time
    assert policy.observed_before_selection == [(), ()]
    assert policy.observed_request_ids == [1, 0]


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


def test_reusing_a_simulator_resets_and_flushes_epsilon_greedy_learning() -> None:
    policy = EpsilonGreedyPolicy(epsilon=0.0)
    simulator = Simulator([make_config(0), make_config(1)], policy, seed=38)
    requests = [Request(request_id=index, arrival_time=float(index)) for index in range(4)]

    first = simulator.run(requests)
    first_counts = policy.observation_counts
    second = simulator.run(requests)

    assert first == second
    assert sum(first_counts.values()) == len(requests)
    assert sum(policy.observation_counts.values()) == len(requests)


def test_ucb_receives_delayed_feedback_before_exact_arrivals_and_flushes_it() -> None:
    seed = 36
    expected_rng = random.Random(seed)
    first_service_time = expected_rng.expovariate(1.0)
    expected_rng.random()
    second_service_time = expected_rng.expovariate(1.0 / 100.0)
    policy = RecordingUCBPolicy(alpha=0.0)
    configs = [make_config(0), ServerConfig(1, 100.0, 0.5, 0.0)]
    requests = [
        Request(request_id=0, arrival_time=0.0),
        Request(request_id=1, arrival_time=0.0),
        Request(request_id=2, arrival_time=first_service_time),
    ]

    outcomes = Simulator(configs, policy, seed=seed).run(requests)
    repeated_policy = UCBPolicy(alpha=0.0)
    repeated_outcomes = Simulator(configs, repeated_policy, seed=seed).run(requests)

    assert second_service_time > first_service_time
    assert [outcome.request_id for outcome in outcomes] == [0, 1, 2]
    assert [outcome.server_id for outcome in outcomes] == [0, 1, 0]
    assert policy.observations_before_selection == [{}, {}, {0: 1}]
    assert policy.selection_counts == {0: 2, 1: 1}
    assert policy.observation_counts == {0: 2, 1: 1}
    assert outcomes == repeated_outcomes
    assert policy.observation_counts == repeated_policy.observation_counts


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


def test_service_time_change_before_and_exactly_at_arrivals_affects_sampling() -> None:
    seed = 41
    expected_rng = random.Random(seed)
    first_service_time = expected_rng.expovariate(1.0 / 2.0)
    expected_rng.random()
    second_service_time = expected_rng.expovariate(1.0 / 3.0)
    expected_rng.random()
    simulator = Simulator(
        [make_config(0)],
        RoundRobinPolicy(),
        seed=seed,
        service_time_changes=[
            ServiceTimeChange(time=0.5, server_id=0, new_mean_service_time=2.0),
            ServiceTimeChange(time=1.0, server_id=0, new_mean_service_time=3.0),
        ],
    )

    outcomes = simulator.run(
        [
            Request(request_id=0, arrival_time=0.5),
            Request(request_id=1, arrival_time=1.0),
        ]
    )

    assert [outcome.service_time for outcome in outcomes] == pytest.approx(
        [first_service_time, second_service_time]
    )
    assert simulator.servers[0].config.mean_service_time == 1.0


def test_service_time_change_after_assignment_does_not_alter_sampled_service_time() -> None:
    seed = 42
    expected_rng = random.Random(seed)
    old_service_time = expected_rng.expovariate(1.0)
    expected_rng.random()
    new_service_time = expected_rng.expovariate(1.0 / 4.0)
    expected_rng.random()
    simulator = Simulator(
        [make_config(0)],
        RoundRobinPolicy(),
        seed=seed,
        service_time_changes=[
            ServiceTimeChange(time=0.1, server_id=0, new_mean_service_time=4.0)
        ],
    )

    outcomes = simulator.run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=1.0),
        ]
    )

    assert outcomes[0].service_time == pytest.approx(old_service_time)
    assert outcomes[1].service_time == pytest.approx(new_service_time)


def test_multiple_equal_time_changes_keep_caller_order() -> None:
    seed = 43
    expected_rng = random.Random(seed)
    expected_service_time = expected_rng.expovariate(1.0 / 3.0)
    expected_rng.random()
    simulator = Simulator(
        [make_config(0)],
        RoundRobinPolicy(),
        seed=seed,
        service_time_changes=[
            ServiceTimeChange(time=0.0, server_id=0, new_mean_service_time=2.0),
            ServiceTimeChange(time=0.0, server_id=0, new_mean_service_time=3.0),
        ],
    )

    outcome = simulator.run([Request(request_id=0, arrival_time=0.0)])[0]

    assert outcome.service_time == pytest.approx(expected_service_time)


def test_out_of_order_or_unknown_service_time_changes_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown server ID"):
        Simulator(
            [make_config(0)],
            RoundRobinPolicy(),
            service_time_changes=[
                ServiceTimeChange(time=0.0, server_id=1, new_mean_service_time=2.0)
            ],
        )
    with pytest.raises(ValueError, match="nondecreasing time order"):
        Simulator(
            [make_config(0)],
            RoundRobinPolicy(),
            service_time_changes=[
                ServiceTimeChange(time=1.0, server_id=0, new_mean_service_time=2.0),
                ServiceTimeChange(time=0.0, server_id=0, new_mean_service_time=3.0),
            ],
        )


def test_service_time_schedule_is_copied_and_reapplied_on_simulator_reuse() -> None:
    seed = 44
    changes = [ServiceTimeChange(time=0.0, server_id=0, new_mean_service_time=2.0)]
    simulator = Simulator(
        [make_config(0)], RoundRobinPolicy(), seed=seed, service_time_changes=changes
    )
    changes.clear()
    requests = [Request(request_id=0, arrival_time=0.0)]

    first = simulator.run(requests)
    second = simulator.run(requests)

    assert first == second
    assert simulator.servers[0].config.mean_service_time == 1.0
    assert simulator.servers[0]._current_mean_service_time == 2.0


def test_policy_is_not_notified_of_changes_and_observes_only_completed_outcomes() -> None:
    policy = ChangeUnawarePolicy()
    outcomes = Simulator(
        [make_config(0)],
        policy,
        seed=46,
        service_time_changes=[
            ServiceTimeChange(time=0.0, server_id=0, new_mean_service_time=2.0)
        ],
    ).run(
        [
            Request(request_id=0, arrival_time=0.0),
            Request(request_id=1, arrival_time=0.1),
        ]
    )

    assert policy.observed_request_ids == [outcome.request_id for outcome in sorted(
        outcomes, key=lambda outcome: outcome.completion_time
    )]


def test_no_service_time_changes_preserve_outcomes_metrics_and_feedback_order() -> None:
    requests = [Request(request_id=index, arrival_time=index * 0.4) for index in range(5)]
    first_policy = CompletionRecordingPolicy()
    second_policy = CompletionRecordingPolicy()
    first_collector = MetricsCollector()
    second_collector = MetricsCollector()

    first_outcomes = Simulator(
        [make_config(0), make_config(1)], first_policy, seed=45
    ).run(requests, metrics_collector=first_collector)
    second_outcomes = Simulator(
        [make_config(0), make_config(1)],
        second_policy,
        seed=45,
        service_time_changes=[],
    ).run(requests, metrics_collector=second_collector)

    assert second_outcomes == first_outcomes
    assert [outcome.request_id for outcome in second_outcomes] == [0, 1, 2, 3, 4]
    assert second_collector.summary() == first_collector.summary()
    assert second_policy.observed_request_ids == first_policy.observed_request_ids


def test_scalar_service_time_changes_are_rejected_for_profile_servers() -> None:
    profile_config = ServerConfig(
        server_id=0,
        mean_service_time=1.0,
        cost_per_request=0.0,
        failure_probability=0.0,
        workload_service_profile=WorkloadServiceProfile(
            small=0.5,
            medium=1.0,
            large=2.0,
        ),
    )

    with pytest.raises(ValueError, match="workload-service profiles"):
        Simulator(
            [profile_config],
            RoundRobinPolicy(),
            service_time_changes=[
                ServiceTimeChange(time=0.0, server_id=0, new_mean_service_time=2.0)
            ],
        )
