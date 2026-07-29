"""Deterministic serial or process-based orchestration for configured runs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import TypeVar

from . import baseline, heterogeneous, regime_change
from .config import ExperimentRunConfig
from .policy_registry import policy_display_name
from .run_artifacts import (
    collect_git_provenance,
    stage_run_directory,
    utc_timestamp,
    write_config_snapshot,
    write_metadata,
)

ExperimentResult = (
    baseline.ExperimentResult
    | regime_change.ExperimentResult
    | heterogeneous.ExperimentResult
)
TrialResult = (
    baseline.TrialResult
    | regime_change.TrialResult
    | heterogeneous.TrialResult
    | heterogeneous.StressTrialResult
)
T = TypeVar("T", bound=TrialResult)


@dataclass(frozen=True)
class TrialTask:
    """One independent trial and its requested presentation order.

    ``request_count``, ``workload_seed``, ``server_count``, and
    ``contextual_backend`` are internal overrides used by performance and
    native-equivalence measurement. Configured experiment tasks retain their
    default values, preserving every scenario's canonical defaults.
    """

    experiment: str
    policy_id: str
    seed: int
    policy_order: int
    seed_order: int
    request_count: int | None = None
    workload_seed: int | None = None
    server_count: int | None = None
    contextual_backend: str = "python"


@dataclass(frozen=True)
class _CompletedTrial:
    """A serializable worker result paired with its task ordering metadata."""

    task: TrialTask
    result: TrialResult


@dataclass(frozen=True)
class CompletedRun:
    """One successfully published config-driven experiment run."""

    run_id: str
    run_dir: Path
    trial_count: int
    elapsed_seconds: float
    experiment_result: ExperimentResult

    @property
    def trials(self) -> tuple[TrialResult, ...]:
        """Expose immutable trial results for existing programmatic callers."""
        return self.experiment_result.trials

    @property
    def summaries(self) -> tuple[object, ...]:
        """Expose immutable aggregate summaries for existing programmatic callers."""
        return self.experiment_result.summaries


class TrialExecutionError(RuntimeError):
    """Identify a configured trial that could not complete successfully."""

    def __init__(self, task: TrialTask, cause: Exception) -> None:
        self.task = task
        self.cause = cause
        super().__init__(
            "Trial failed:\n"
            f"  experiment: {task.experiment}\n"
            f"  policy: {task.policy_id}\n"
            f"  seed: {task.seed}\n\n"
            f"{type(cause).__name__}: {cause}"
        )


def validate_worker_count(workers: int) -> None:
    """Reject worker counts that cannot select a deterministic execution path."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be an integer greater than or equal to 1")


def build_trial_tasks(config: ExperimentRunConfig) -> tuple[TrialTask, ...]:
    """Build policy-major tasks while preserving the config's exact order."""
    return tuple(
        TrialTask(
            experiment=config.experiment,
            policy_id=policy_id,
            seed=seed,
            policy_order=policy_order,
            seed_order=seed_order,
        )
        for policy_order, policy_id in enumerate(config.policies)
        for seed_order, seed in enumerate(config.seeds)
    )


def run_configured_experiment(
    config: ExperimentRunConfig, workers: int = 1
) -> CompletedRun:
    """Run one configured experiment without letting worker count affect results.

    Workers receive only immutable task metadata. Each worker calls the
    existing one-trial function, which builds its own policy, servers,
    simulator, metric collector, and scenario workload. The parent restores
    config order, creates all artifacts in a temporary directory, and publishes
    that directory only after every artifact succeeds.
    """
    validate_worker_count(workers)
    staged_run = stage_run_directory(config.output_dir, config.experiment)
    started_at_utc = utc_timestamp()
    started_at = perf_counter()
    git_commit, git_dirty = collect_git_provenance()

    try:
        write_config_snapshot(config, staged_run.temporary_dir / "config.json")
        tasks = build_trial_tasks(config)
        trial_results = execute_trial_tasks(tasks, workers)
        experiment_result = _aggregate_and_write(
            config, trial_results, output_dir=staged_run.temporary_dir
        )
        elapsed_seconds = perf_counter() - started_at
        completed_at_utc = utc_timestamp()
        write_metadata(
            staged_run.temporary_dir / "metadata.json",
            run_id=staged_run.run_id,
            config=config,
            worker_count=workers,
            trial_count=len(trial_results),
            started_at_utc=started_at_utc,
            completed_at_utc=completed_at_utc,
            elapsed_seconds=elapsed_seconds,
            git_commit=git_commit,
            git_dirty=git_dirty,
        )
        run_dir = staged_run.publish()
    except Exception:
        staged_run.cleanup()
        raise

    return CompletedRun(
        run_id=staged_run.run_id,
        run_dir=run_dir,
        trial_count=len(trial_results),
        elapsed_seconds=elapsed_seconds,
        experiment_result=experiment_result,
    )


def execute_trial_tasks(tasks: tuple[TrialTask, ...], workers: int) -> list[TrialResult]:
    """Execute independent tasks and return results in stable task order.

    This is the execution-and-collection path shared by configured runs and
    the benchmark.  It deliberately performs no aggregation, CSV writing, or
    plot generation.
    """
    validate_worker_count(workers)
    completed_trials = _execute_trial_tasks(tasks, workers)
    return [completed.result for completed in _restore_task_order(completed_trials)]


def _execute_trial_tasks(
    tasks: tuple[TrialTask, ...], workers: int
) -> list[_CompletedTrial]:
    """Execute tasks serially or in fresh spawn-compatible worker processes."""
    if workers == 1:
        return [_run_task_or_raise(task) for task in tasks]

    completed_trials: list[_CompletedTrial] = []
    # Explicit spawn support prevents this code from depending on forked
    # process memory and matches macOS's normal multiprocessing behavior.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as executor:
        futures = {
            executor.submit(_run_trial_task, task): task
            for task in tasks
        }
        for future in as_completed(futures):
            task = futures[future]
            try:
                completed_trials.append(future.result())
            except Exception as error:
                for pending_future in futures:
                    pending_future.cancel()
                raise TrialExecutionError(task, error) from error
    return completed_trials


def _run_task_or_raise(task: TrialTask) -> _CompletedTrial:
    """Run a serial task while giving failures the same context as pool work."""
    try:
        return _run_trial_task(task)
    except Exception as error:
        raise TrialExecutionError(task, error) from error


def _run_trial_task(task: TrialTask) -> _CompletedTrial:
    """Construct fresh trial state locally and return only immutable metrics."""
    policy_name = policy_display_name(task.policy_id)
    if task.experiment == "baseline":
        result: TrialResult = baseline.run_trial(
            policy_name, task.seed, trial=task.seed_order
        )
    elif task.experiment == "regime_change":
        result = regime_change.run_trial(
            policy_name, task.seed, trial=task.seed_order
        )
    elif task.experiment == "heterogeneous":
        heterogeneous_arguments: dict[str, int] = {}
        if task.request_count is not None:
            heterogeneous_arguments["request_count"] = task.request_count
        if task.workload_seed is not None:
            heterogeneous_arguments["workload_seed"] = task.workload_seed
        result = heterogeneous.run_trial(
            policy_name,
            task.seed,
            trial=task.seed_order,
            contextual_backend=task.contextual_backend,
            **heterogeneous_arguments,
        )
    elif task.experiment == "heterogeneous_stress":
        if task.request_count is None or task.workload_seed is None:
            raise ValueError("stress trials require request_count and workload_seed")
        if task.server_count is None:
            raise ValueError("stress trials require server_count")
        result = heterogeneous.run_stress_trial(
            policy_name,
            task.seed,
            request_count=task.request_count,
            server_count=task.server_count,
            workload_seed=task.workload_seed,
            contextual_backend=task.contextual_backend,
        )
    else:
        raise ValueError(f"unsupported experiment {task.experiment!r}")
    return _CompletedTrial(task=task, result=result)


def _restore_task_order(
    completed_trials: list[_CompletedTrial],
) -> list[_CompletedTrial]:
    """Discard process completion order in favor of explicit config ordering."""
    return sorted(
        completed_trials,
        key=lambda completed: (
            completed.task.policy_order,
            completed.task.seed_order,
        ),
    )


def _aggregate_and_write(
    config: ExperimentRunConfig, trial_results: list[TrialResult], *, output_dir: Path
) -> ExperimentResult:
    """Aggregate and write only after every configured trial succeeded."""
    output_dir = Path(output_dir)

    if config.experiment == "baseline":
        trials = _expect_trial_type(trial_results, baseline.TrialResult)
        summaries = baseline.aggregate_trial_results(trials)
        baseline.write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
        baseline.write_summary_metrics_csv(summaries, output_dir / "summary_metrics.csv")
        from .plotting import create_baseline_plots

        create_baseline_plots(summaries, output_dir / "plots")
        return baseline.ExperimentResult(
            trials=tuple(trials), summaries=tuple(summaries)
        )

    if config.experiment == "regime_change":
        trials = _expect_trial_type(trial_results, regime_change.TrialResult)
        summaries = regime_change.aggregate_trial_results(trials)
        regime_change.write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
        regime_change.write_summary_metrics_csv(summaries, output_dir / "summary_metrics.csv")
        from .plotting import create_regime_change_plots

        create_regime_change_plots(summaries, output_dir / "plots")
        return regime_change.ExperimentResult(
            trials=tuple(trials), summaries=tuple(summaries)
        )

    if config.experiment == "heterogeneous":
        trials = _expect_trial_type(trial_results, heterogeneous.TrialResult)
        summaries = heterogeneous.aggregate_trial_results(trials)
        heterogeneous.write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
        heterogeneous.write_summary_metrics_csv(
            summaries, output_dir / "summary_metrics.csv"
        )
        from .plotting import create_heterogeneous_plots

        create_heterogeneous_plots(summaries, output_dir / "plots")
        return heterogeneous.ExperimentResult(
            trials=tuple(trials), summaries=tuple(summaries)
        )

    raise ValueError(f"unsupported experiment {config.experiment!r}")


def _expect_trial_type(
    trial_results: list[TrialResult], expected_type: type[T]
) -> list[T]:
    """Narrow an internal union after dispatching by canonical experiment."""
    if not all(isinstance(result, expected_type) for result in trial_results):
        raise RuntimeError("trial result type did not match its configured experiment")
    return [result for result in trial_results if isinstance(result, expected_type)]
