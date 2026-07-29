"""Routing policies for the simple resource-allocation simulator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite, log, sqrt
import random
from collections.abc import Sequence
from typing import Protocol

from .models import Request, RequestOutcome, WorkloadClass
from .native import NATIVE_AVAILABLE, _native_select_server_index_prepared
from .server import Server


@dataclass(frozen=True)
class CandidateEvaluationDiagnostics:
    """Summary of normal-path contextual candidate scoring.

    The contextual policy records this only when explicitly requested.  A
    normal-path selection scores every server after contextual cold start and
    pending-feedback fallback have finished; those preliminary scans are not
    candidate-score evaluations.
    """

    normal_path_selections: int
    total_candidate_evaluations: int
    mean_candidate_evaluations: float
    p95_candidate_evaluations: int
    max_candidate_evaluations: int


class _CandidateEvaluationAccumulator:
    """Keep opt-in candidate-score diagnostics without retaining every sample."""

    def __init__(self) -> None:
        self.normal_path_selections = 0
        self.total_candidate_evaluations = 0
        self.max_candidate_evaluations = 0
        self._histogram: dict[int, int] = {}

    def record(self, candidate_evaluations: int) -> None:
        """Record one completed normal-path candidate scan."""
        self.normal_path_selections += 1
        self.total_candidate_evaluations += candidate_evaluations
        self.max_candidate_evaluations = max(
            self.max_candidate_evaluations, candidate_evaluations
        )
        self._histogram[candidate_evaluations] = (
            self._histogram.get(candidate_evaluations, 0) + 1
        )

    def snapshot(self) -> CandidateEvaluationDiagnostics:
        """Return a compact immutable summary using nearest-rank p95."""
        if self.normal_path_selections == 0:
            return CandidateEvaluationDiagnostics(0, 0, 0.0, 0, 0)

        p95_rank = (95 * self.normal_path_selections + 99) // 100
        cumulative_count = 0
        p95_candidate_evaluations = 0
        for candidate_evaluations in sorted(self._histogram):
            cumulative_count += self._histogram[candidate_evaluations]
            if cumulative_count >= p95_rank:
                p95_candidate_evaluations = candidate_evaluations
                break

        return CandidateEvaluationDiagnostics(
            normal_path_selections=self.normal_path_selections,
            total_candidate_evaluations=self.total_candidate_evaluations,
            mean_candidate_evaluations=(
                self.total_candidate_evaluations / self.normal_path_selections
            ),
            p95_candidate_evaluations=p95_candidate_evaluations,
            max_candidate_evaluations=self.max_candidate_evaluations,
        )


class RoutingPolicy(Protocol):
    """Choose a server from visible state and learn only from completions.

    Policies receive a request and the current ``ServerState`` values when
    assigning. They do not receive a server's hidden service-time mean, and
    ``observe`` is called only after the assigned request completes.
    """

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


class UCBPolicy:
    """Learn intrinsic service speed with delayed upper-confidence feedback.

    Service time is minimized, so the usual UCB reward is represented as
    ``-service_time``. Among servers with completed observations, this policy
    maximizes ``-mean_service_time + alpha * sqrt(2 * log(total) / count)``.
    That is an optimistic lower confidence bound on service time. It is
    intentionally queue-blind: visible load and queue delay are not inputs.

    Before every server has been selected once, selection follows server
    sequence order. This practical cold-start rule prevents delayed feedback
    from repeatedly assigning the initial burst to the first server.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if not isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and greater than or equal to 0.0")

        self.alpha = alpha
        self.reset()

    @property
    def selection_counts(self) -> dict[int, int]:
        """Return a copy of each server's immediate assignment count."""
        return dict(self._selection_counts)

    @property
    def observation_counts(self) -> dict[int, int]:
        """Return a copy of the completed-outcome count for each server."""
        return dict(self._observation_counts)

    @property
    def estimated_mean_service_times(self) -> dict[int, float]:
        """Return a copy of each server's running mean service time."""
        return dict(self._estimated_mean_service_times)

    def reset(self) -> None:
        """Clear assignment and learning state while retaining ``alpha``."""
        self._selection_counts: dict[int, int] = {}
        self._observation_counts: dict[int, int] = {}
        self._estimated_mean_service_times: dict[int, float] = {}

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Select a server using delayed-feedback cold start and UCB scores."""
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")

        for index, server in enumerate(servers):
            if self._selection_counts.get(server.config.server_id, 0) == 0:
                return self._record_selection(index, servers)

        eligible_indexes = [
            index
            for index, server in enumerate(servers)
            if self._observation_counts.get(server.config.server_id, 0) > 0
        ]
        if not eligible_indexes:
            selected_index = min(
                range(len(servers)),
                key=lambda index: (
                    self._selection_counts.get(servers[index].config.server_id, 0),
                    index,
                ),
            )
            return self._record_selection(selected_index, servers)

        total_observations = sum(self._observation_counts.values())
        selected_index = max(
            eligible_indexes,
            key=lambda index: (
                self._ucb_score(servers[index].config.server_id, total_observations),
                -index,
            ),
        )
        return self._record_selection(selected_index, servers)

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

    def _record_selection(self, index: int, servers: Sequence[Server]) -> int:
        """Increment the selected server's immediate assignment count."""
        server_id = servers[index].config.server_id
        self._selection_counts[server_id] = self._selection_counts.get(server_id, 0) + 1
        return index

    def _ucb_score(self, server_id: int, total_observations: int) -> float:
        """Return the optimistic UCB score for one observed server."""
        observation_count = self._observation_counts[server_id]
        mean_service_time = self._estimated_mean_service_times[server_id]
        return -mean_service_time + self.alpha * sqrt(
            2.0 * log(total_observations) / observation_count
        )


class QueueAwareUCBPolicy:
    """Route with UCB service-time estimates adjusted for visible FIFO load.

    Completed outcomes update only intrinsic service-time estimates.  At each
    normal routing decision, the policy combines an optimistic estimate with
    the observable request count to estimate the latency of one more request.
    This is a project-specific heuristic for comparable-size requests on
    capacity-one FIFO servers; it is not a general textbook UCB variant.
    """

    _MINIMUM_SERVICE_TIME = 1e-9

    def __init__(self, alpha: float = 1.0) -> None:
        if not isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and greater than or equal to 0.0")

        self.alpha = alpha
        self.reset()

    @property
    def selection_counts(self) -> dict[int, int]:
        """Return a copy of each server's immediate assignment count."""
        return dict(self._selection_counts)

    @property
    def observation_counts(self) -> dict[int, int]:
        """Return a copy of the completed-outcome count for each server."""
        return dict(self._observation_counts)

    @property
    def estimated_mean_service_times(self) -> dict[int, float]:
        """Return a copy of each server's running mean service time."""
        return dict(self._estimated_mean_service_times)

    def reset(self) -> None:
        """Clear assignment and learning state while retaining ``alpha``."""
        self._selection_counts: dict[int, int] = {}
        self._observation_counts: dict[int, int] = {}
        self._estimated_mean_service_times: dict[int, float] = {}

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Select by predicted latency using only completed feedback and load.

        Servers receive one sequence-ordered assignment before any second
        assignment.  After that, servers awaiting their first completion stay
        in deterministic rotation by their assignment count, so no hidden
        server configuration is needed while feedback is delayed.
        """
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")

        for index, server in enumerate(servers):
            if self._selection_counts.get(server.config.server_id, 0) == 0:
                return self._record_selection(index, servers)

        unobserved_indexes = [
            index
            for index, server in enumerate(servers)
            if self._observation_counts.get(server.config.server_id, 0) == 0
        ]
        if unobserved_indexes:
            selected_index = min(
                unobserved_indexes,
                key=lambda index: (
                    self._selection_counts.get(servers[index].config.server_id, 0),
                    index,
                ),
            )
            return self._record_selection(selected_index, servers)

        total_observations = sum(self._observation_counts.values())
        selected_index = min(
            range(len(servers)),
            key=lambda index: (
                self._predicted_latency(
                    servers[index].config.server_id,
                    servers[index].state.total_requests_in_system,
                    total_observations,
                ),
                index,
            ),
        )
        return self._record_selection(selected_index, servers)

    def observe(self, outcome: RequestOutcome) -> None:
        """Update one server's incremental mean from a completed outcome."""
        server_id = outcome.server_id
        old_count = self._observation_counts.get(server_id, 0)
        new_count = old_count + 1
        old_mean = self._estimated_mean_service_times.get(server_id, 0.0)

        self._observation_counts[server_id] = new_count
        self._estimated_mean_service_times[server_id] = old_mean + (
            outcome.service_time - old_mean
        ) / new_count

    def _record_selection(self, index: int, servers: Sequence[Server]) -> int:
        """Increment the selected server's immediate assignment count."""
        server_id = servers[index].config.server_id
        self._selection_counts[server_id] = self._selection_counts.get(server_id, 0) + 1
        return index

    def _predicted_latency(
        self,
        server_id: int,
        outstanding_requests: int,
        total_observations: int,
    ) -> float:
        """Estimate one new request's FIFO latency from learned speed and load."""
        return (outstanding_requests + 1) * self._optimistic_service_time(
            server_id, total_observations
        )

    def _optimistic_service_time(
        self, server_id: int, total_observations: int
    ) -> float:
        """Return a positive lower-confidence estimate of service time."""
        observation_count = self._observation_counts[server_id]
        mean_service_time = self._estimated_mean_service_times[server_id]
        bonus = self.alpha * sqrt(
            2.0 * log(total_observations) / observation_count
        )
        return max(mean_service_time - bonus, self._MINIMUM_SERVICE_TIME)


class ContextualQueueAwareUCBPolicy:
    """Route with workload-specific UCB estimates and observable FIFO load.

    ``Request.workload_class`` is a small, categorical context.  The policy
    learns one running service-time mean for every ``(server_id,
    workload_class)`` pair and uses only completed feedback.  Its latency
    estimate treats outstanding work as if it had the current request's
    service behavior, so mixed-class queues make this a useful heuristic, not
    an exact expected completion-time model.
    """

    _MINIMUM_SERVICE_TIME = 1e-9
    _WORKLOAD_CLASSES = (
        WorkloadClass.SMALL,
        WorkloadClass.MEDIUM,
        WorkloadClass.LARGE,
    )

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        collect_candidate_evaluations: bool = False,
        backend: str = "python",
    ) -> None:
        if not isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and greater than or equal to 0.0")
        if not isinstance(collect_candidate_evaluations, bool):
            raise TypeError("collect_candidate_evaluations must be a boolean")
        if backend not in {"python", "native"}:
            raise ValueError("backend must be either 'python' or 'native'")
        if backend == "native" and not NATIVE_AVAILABLE:
            raise RuntimeError(
                "native Contextual Queue-Aware UCB support is unavailable; "
                "install the project with a working C++ compiler and pybind11"
            )

        self.alpha = alpha
        self.backend = backend
        self._collect_candidate_evaluations = collect_candidate_evaluations
        self.reset()

    @property
    def selection_counts(self) -> dict[tuple[int, WorkloadClass], int]:
        """Return copied immediate assignment counts by server and class."""
        return self._diagnostic_counts(self._selection_counts)

    @property
    def observation_counts(self) -> dict[tuple[int, WorkloadClass], int]:
        """Return copied completed-outcome counts by server and class."""
        return self._diagnostic_counts(self._observation_counts)

    @property
    def estimated_mean_service_times(self) -> dict[tuple[int, WorkloadClass], float]:
        """Return copied running service-time means by server and class."""
        return {
            (server_id, workload_class): self._estimated_mean_service_times[
                workload_index
            ][server_index]
            for workload_index, workload_class in enumerate(self._WORKLOAD_CLASSES)
            for server_index, server_id in enumerate(self._server_ids)
            if self._observation_counts[workload_index][server_index] > 0
        }

    @property
    def pending_request_contexts(self) -> dict[int, WorkloadClass]:
        """Return copied request contexts awaiting delayed feedback."""
        return {
            request_id: self._WORKLOAD_CLASSES[workload_index]
            for request_id, workload_index in self._pending_request_context.items()
        }

    @property
    def candidate_evaluation_diagnostics(self) -> CandidateEvaluationDiagnostics | None:
        """Return opt-in normal-path candidate-score diagnostics, if enabled.

        This is deliberately separate from simulation metrics and experiment
        artifacts.  It exists to measure selector work without changing a
        canonical scientific-result schema.
        """
        if self._candidate_evaluation_accumulator is None:
            return None
        return self._candidate_evaluation_accumulator.snapshot()

    def reset(self) -> None:
        """Clear contextual assignments and estimates while retaining ``alpha``."""
        # These matrices are indexed as [workload class index][server sequence
        # index]. Context-major rows let a native normal-path call borrow its
        # current class's stable Python lists directly. The simulator provides
        # one stable, unique server sequence per run; server IDs remain
        # available for diagnostics and delayed feedback.
        self._server_ids: tuple[int, ...] = ()
        self._server_indexes_by_id: dict[int, int] = {}
        self._selection_counts: list[list[int]] = []
        self._observation_counts: list[list[int]] = []
        self._estimated_mean_service_times: list[list[float]] = []
        # This is a cache of externally visible state, not policy state. It is
        # overwritten from every server immediately before each native call.
        self._native_outstanding_counts: list[int] = []
        self._pending_request_context: dict[int, int] = {}
        self._candidate_evaluation_accumulator = (
            _CandidateEvaluationAccumulator()
            if self._collect_candidate_evaluations
            else None
        )

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Select a server from contextual UCB estimates and visible load.

        Each workload class has an independent sequence-ordered cold start.
        If an entire class's initial assignments are still pending, or a pair
        still lacks feedback, selection rotates deterministically among the
        unobserved pairs by contextual assignment count and server index.
        """
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")

        if not self._server_ids:
            self._initialize_contextual_storage(servers)
        workload_index = self._workload_index(request.workload_class)
        selection_counts = self._selection_counts[workload_index]
        for index in range(len(servers)):
            if selection_counts[index] == 0:
                return self._record_selection(index, request, workload_index)

        observation_counts = self._observation_counts[workload_index]
        selected_index = -1
        fewest_assignments = 0
        for index in range(len(servers)):
            if observation_counts[index] != 0:
                continue
            assignment_count = selection_counts[index]
            if (
                selected_index == -1
                or assignment_count < fewest_assignments
            ):
                selected_index = index
                fewest_assignments = assignment_count
        if selected_index != -1:
            return self._record_selection(selected_index, request, workload_index)

        diagnostics = self._candidate_evaluation_accumulator
        if diagnostics is not None:
            diagnostics.record(len(servers))
        if self.backend == "native":
            (
                estimated_mean_service_times,
                observation_counts,
                outstanding_counts,
                total_context_observations,
            ) = self._prepare_native_inputs(servers, workload_index)
            selected_index = _native_select_server_index_prepared(
                estimated_mean_service_times,
                observation_counts,
                outstanding_counts,
                total_context_observations,
                self.alpha,
            )
        else:
            alpha = self.alpha
            total_context_observations = sum(observation_counts)
            log_total_context_observations = log(total_context_observations)
            estimated_mean_service_times = self._estimated_mean_service_times[
                workload_index
            ]
            minimum_service_time = self._MINIMUM_SERVICE_TIME
            selected_index = 0
            best_predicted_latency = float("inf")
            for index, server in enumerate(servers):
                observation_count = observation_counts[index]
                mean_service_time = estimated_mean_service_times[index]
                bonus = alpha * sqrt(
                    2.0 * log_total_context_observations / observation_count
                )
                optimistic_service_time = max(
                    mean_service_time - bonus,
                    minimum_service_time,
                )
                predicted_latency = (
                    server.state.total_requests_in_system + 1
                ) * optimistic_service_time
                if predicted_latency < best_predicted_latency:
                    selected_index = index
                    best_predicted_latency = predicted_latency

        return self._record_selection(selected_index, request, workload_index)

    def observe(self, outcome: RequestOutcome) -> None:
        """Learn an assigned request's service time using its saved context."""
        try:
            workload_index = self._pending_request_context.pop(outcome.request_id)
        except KeyError as error:
            raise ValueError(
                "cannot observe an outcome for unknown request ID "
                f"{outcome.request_id}"
            ) from error

        server_index = self._server_indexes_by_id[outcome.server_id]
        observation_counts = self._observation_counts[workload_index]
        estimated_mean_service_times = self._estimated_mean_service_times[workload_index]
        old_count = observation_counts[server_index]
        new_count = old_count + 1
        old_mean = estimated_mean_service_times[server_index]

        observation_counts[server_index] = new_count
        estimated_mean_service_times[server_index] = old_mean + (
            outcome.service_time - old_mean
        ) / new_count

    def _record_selection(
        self,
        index: int,
        request: Request,
        workload_index: int,
    ) -> int:
        """Record the immediate assignment and context needed for feedback."""
        if request.request_id in self._pending_request_context:
            raise ValueError(
                "cannot register duplicate pending request ID "
                f"{request.request_id}"
            )

        self._selection_counts[workload_index][index] += 1
        self._pending_request_context[request.request_id] = workload_index
        return index

    def _initialize_contextual_storage(self, servers: Sequence[Server]) -> None:
        """Bind compact contextual storage to the run's stable server sequence."""
        self._server_ids = tuple(server.config.server_id for server in servers)
        self._server_indexes_by_id = {
            server_id: index for index, server_id in enumerate(self._server_ids)
        }
        server_count = len(servers)
        workload_count = len(self._WORKLOAD_CLASSES)
        self._selection_counts = [[0] * server_count for _ in range(workload_count)]
        self._observation_counts = [[0] * server_count for _ in range(workload_count)]
        self._estimated_mean_service_times = [
            [0.0] * server_count for _ in range(workload_count)
        ]
        self._native_outstanding_counts = [0] * server_count

    def _prepare_native_inputs(
        self, servers: Sequence[Server], workload_index: int
    ) -> tuple[list[float], list[int], list[int], int]:
        """Return current-class lists and freshly observed visible load.

        The mean and count rows are authoritative Python policy state and are
        borrowed by the binding. Outstanding load belongs to ``ServerState``;
        the policy reuses one Python-owned buffer only as an immediate snapshot
        of that state, so it cannot become an independent source of truth.
        """
        outstanding_counts = self._native_outstanding_counts
        for index, server in enumerate(servers):
            outstanding_counts[index] = server.state.total_requests_in_system
        observation_counts = self._observation_counts[workload_index]
        return (
            self._estimated_mean_service_times[workload_index],
            observation_counts,
            outstanding_counts,
            sum(observation_counts),
        )

    def _diagnostic_counts(
        self, counts: list[list[int]]
    ) -> dict[tuple[int, WorkloadClass], int]:
        """Reconstruct copied tuple-key diagnostics outside the hot path."""
        return {
            (server_id, workload_class): counts[workload_index][server_index]
            for workload_index, workload_class in enumerate(self._WORKLOAD_CLASSES)
            for server_index, server_id in enumerate(self._server_ids)
            if counts[workload_index][server_index] > 0
        }

    @staticmethod
    def _workload_index(workload_class: WorkloadClass) -> int:
        """Map the three supported workload classes without enum hashing."""
        if workload_class is WorkloadClass.SMALL:
            return 0
        if workload_class is WorkloadClass.MEDIUM:
            return 1
        if workload_class is WorkloadClass.LARGE:
            return 2
        raise TypeError("workload_class must be a WorkloadClass")

    def _predicted_latency(
        self,
        server_id: int,
        workload_class: WorkloadClass,
        outstanding_requests: int,
        total_context_observations: int,
    ) -> float:
        """Estimate FIFO latency by treating queued work as the current class."""
        return (outstanding_requests + 1) * self._optimistic_service_time(
            server_id, workload_class, total_context_observations
        )

    def _optimistic_service_time(
        self,
        server_id: int,
        workload_class: WorkloadClass,
        total_context_observations: int,
    ) -> float:
        """Return a positive contextual lower-confidence service-time estimate."""
        server_index = self._server_indexes_by_id[server_id]
        workload_index = self._workload_index(workload_class)
        observation_count = self._observation_counts[workload_index][server_index]
        mean_service_time = self._estimated_mean_service_times[workload_index][
            server_index
        ]
        bonus = self.alpha * sqrt(
            2.0 * log(total_context_observations) / observation_count
        )
        return max(mean_service_time - bonus, self._MINIMUM_SERVICE_TIME)


class SlidingWindowUCBPolicy:
    """Learn service speed with UCB scores over recent completion feedback.

    The window contains the most recent completed outcomes globally, in the
    order that feedback reaches the policy. This lets estimates forget stale
    service times after a regime change, while intentionally remaining
    queue-blind: a server believed to be fast can still receive too much work.
    """

    def __init__(self, alpha: float = 1.0, window_size: int = 50) -> None:
        if not isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and greater than or equal to 0.0")
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError("window_size must be an integer")
        if window_size < 1:
            raise ValueError("window_size must be at least 1")

        self.alpha = alpha
        self.window_size = window_size
        self.reset()

    @property
    def selection_counts(self) -> dict[int, int]:
        """Return copied lifetime assignment counts by server ID."""
        return dict(self._selection_counts)

    @property
    def observation_counts(self) -> dict[int, int]:
        """Return copied lifetime completed-outcome counts by server ID."""
        return dict(self._observation_counts)

    @property
    def pending_counts(self) -> dict[int, int]:
        """Return copied counts of selected requests awaiting feedback."""
        return dict(self._pending_counts)

    @property
    def window_observation_counts(self) -> dict[int, int]:
        """Return copied completed-outcome counts in the current window."""
        return dict(self._window_observation_counts)

    @property
    def estimated_mean_service_times(self) -> dict[int, float]:
        """Return copied service-time means calculated from the current window."""
        return {
            server_id: self._window_service_time_sums[server_id] / count
            for server_id, count in self._window_observation_counts.items()
        }

    @property
    def observation_window(self) -> tuple[tuple[int, float], ...]:
        """Return an immutable snapshot of ``(server_id, service_time)`` feedback."""
        return tuple(self._observation_window)

    def reset(self) -> None:
        """Clear learned and delayed-feedback state while retaining configuration."""
        self._selection_counts: dict[int, int] = {}
        self._observation_counts: dict[int, int] = {}
        self._pending_counts: dict[int, int] = {}
        self._window_observation_counts: dict[int, int] = {}
        self._window_service_time_sums: dict[int, float] = {}
        self._observation_window: deque[tuple[int, float]] = deque()

    def select_server(
        self,
        request: Request,
        servers: Sequence[Server],
        rng: random.Random,
    ) -> int:
        """Select with a cold start, window refreshes, then recent UCB scores."""
        if not servers:
            raise ValueError("cannot select a server from an empty server collection")

        for index, server in enumerate(servers):
            server_id = server.config.server_id
            if self._selection_counts.get(server_id, 0) == 0:
                return self._record_selection(index, servers)

        for index, server in enumerate(servers):
            server_id = server.config.server_id
            if (
                self._window_observation_counts.get(server_id, 0) == 0
                and self._pending_counts.get(server_id, 0) == 0
            ):
                return self._record_selection(index, servers)

        eligible_indexes = [
            index
            for index, server in enumerate(servers)
            if self._window_observation_counts.get(server.config.server_id, 0) > 0
        ]
        if not eligible_indexes:
            selected_index = min(
                range(len(servers)),
                key=lambda index: (
                    self._pending_counts.get(servers[index].config.server_id, 0),
                    self._selection_counts.get(servers[index].config.server_id, 0),
                    index,
                ),
            )
            return self._record_selection(selected_index, servers)

        total_window_observations = len(self._observation_window)
        selected_index = max(
            eligible_indexes,
            key=lambda index: (
                self._ucb_score(
                    servers[index].config.server_id, total_window_observations
                ),
                -index,
            ),
        )
        return self._record_selection(selected_index, servers)

    def observe(self, outcome: RequestOutcome) -> None:
        """Record one completed outcome and evict stale global-window feedback."""
        server_id = outcome.server_id
        pending_count = self._pending_counts.get(server_id, 0)
        if pending_count == 0:
            raise ValueError(
                "cannot observe an outcome for server "
                f"{server_id} because its pending count would become negative"
            )

        self._pending_counts[server_id] = pending_count - 1
        self._observation_counts[server_id] = (
            self._observation_counts.get(server_id, 0) + 1
        )
        self._add_window_observation(server_id, outcome.service_time)

    def _record_selection(self, index: int, servers: Sequence[Server]) -> int:
        """Record an immediate assignment and its pending future feedback."""
        server_id = servers[index].config.server_id
        self._selection_counts[server_id] = self._selection_counts.get(server_id, 0) + 1
        self._pending_counts[server_id] = self._pending_counts.get(server_id, 0) + 1
        return index

    def _add_window_observation(self, server_id: int, service_time: float) -> None:
        """Add feedback, then incrementally evict the oldest global observation."""
        self._observation_window.append((server_id, service_time))
        self._window_observation_counts[server_id] = (
            self._window_observation_counts.get(server_id, 0) + 1
        )
        self._window_service_time_sums[server_id] = (
            self._window_service_time_sums.get(server_id, 0.0) + service_time
        )

        if len(self._observation_window) > self.window_size:
            evicted_server_id, evicted_service_time = self._observation_window.popleft()
            remaining_count = self._window_observation_counts[evicted_server_id] - 1
            remaining_sum = (
                self._window_service_time_sums[evicted_server_id]
                - evicted_service_time
            )
            if remaining_count == 0:
                del self._window_observation_counts[evicted_server_id]
                del self._window_service_time_sums[evicted_server_id]
            else:
                self._window_observation_counts[evicted_server_id] = remaining_count
                self._window_service_time_sums[evicted_server_id] = remaining_sum

    def _ucb_score(self, server_id: int, total_window_observations: int) -> float:
        """Return the recent-window UCB score for one currently observed server."""
        observation_count = self._window_observation_counts[server_id]
        mean_service_time = (
            self._window_service_time_sums[server_id] / observation_count
        )
        return -mean_service_time + self.alpha * sqrt(
            2.0 * log(total_window_observations) / observation_count
        )
