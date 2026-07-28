from __future__ import annotations

import csv
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from adaptive_resource_lab.config import ExperimentRunConfig, load_experiment_config
from adaptive_resource_lab.runner import (
    TrialExecutionError,
    _CompletedTrial,
    _restore_task_order,
    build_trial_tasks,
    run_configured_experiment,
    validate_worker_count,
)


def _process_pool_is_available() -> bool:
    """Return whether this environment permits ProcessPoolExecutor resources."""
    try:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn")
        ):
            pass
    except (NotImplementedError, OSError):
        return False
    return True


requires_process_pool = pytest.mark.skipif(
    not _process_pool_is_available(),
    reason="the current environment does not permit ProcessPoolExecutor semaphores",
)


@pytest.mark.parametrize(
    ("experiment", "policy", "expected_display_name"),
    [
        ("baseline", "least_loaded", "Least Loaded"),
        ("regime_change", "queue_aware_ucb", "Queue-Aware UCB"),
        (
            "heterogeneous",
            "contextual_queue_aware_ucb",
            "Contextual Queue-Aware UCB",
        ),
    ],
)
def test_dispatches_each_experiment_to_a_self_contained_run_directory(
    tmp_path: Path,
    experiment: str,
    policy: str,
    expected_display_name: str,
) -> None:
    output_dir = tmp_path / experiment
    completed_run = run_configured_experiment(
        ExperimentRunConfig(
            experiment=experiment,
            policies=(policy,),
            seeds=(7,),
            output_dir=output_dir,
        )
    )

    assert len(completed_run.trials) == 1
    assert len(completed_run.summaries) == 1
    assert completed_run.trials[0].policy == expected_display_name
    assert completed_run.trials[0].seed == 7
    assert completed_run.run_dir.parent == output_dir
    for filename in ("config.json", "metadata.json", "trial_metrics.csv", "summary_metrics.csv"):
        assert (completed_run.run_dir / filename).is_file()
    assert (completed_run.run_dir / "plots").is_dir()


def test_selected_policy_and_seed_order_are_preserved(tmp_path: Path) -> None:
    output_dir = tmp_path / "subset"
    completed_run = run_configured_experiment(
        ExperimentRunConfig(
            experiment="baseline",
            policies=("ucb", "random"),
            seeds=(9, 2),
            output_dir=output_dir,
        )
    )

    assert [(trial.policy, trial.seed) for trial in completed_run.trials] == [
        ("UCB", 9),
        ("UCB", 2),
        ("Random", 9),
        ("Random", 2),
    ]
    with (completed_run.run_dir / "trial_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    assert [(row["policy"], int(row["seed"])) for row in rows] == [
        ("UCB", 9),
        ("UCB", 2),
        ("Random", 9),
        ("Random", 2),
    ]


def test_policy_order_does_not_change_each_policy_seed_result(tmp_path: Path) -> None:
    first_directory = tmp_path / "first-order"
    second_directory = tmp_path / "second-order"
    first_run = run_configured_experiment(
        ExperimentRunConfig(
            experiment="baseline",
            policies=("random", "least_loaded"),
            seeds=(0,),
            output_dir=first_directory,
        )
    )
    second_run = run_configured_experiment(
        ExperimentRunConfig(
            experiment="baseline",
            policies=("least_loaded", "random"),
            seeds=(0,),
            output_dir=second_directory,
        )
    )

    assert [(trial.policy, trial.seed) for trial in first_run.trials] == [
        ("Random", 0),
        ("Least Loaded", 0),
    ]
    assert [(trial.policy, trial.seed) for trial in second_run.trials] == [
        ("Least Loaded", 0),
        ("Random", 0),
    ]
    assert _rows_by_policy_and_seed(first_run.run_dir) == _rows_by_policy_and_seed(
        second_run.run_dir
    )


def test_configured_run_csvs_are_deterministic_across_output_directories(
    tmp_path: Path,
) -> None:
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_config = _load_small_baseline_config(tmp_path / "first.json", first_directory)
    second_config = _load_small_baseline_config(
        tmp_path / "second.json", second_directory
    )

    first_run = run_configured_experiment(first_config)
    second_run = run_configured_experiment(second_config)

    for filename in ("trial_metrics.csv", "summary_metrics.csv"):
        assert (first_run.run_dir / filename).read_text(encoding="utf-8") == (
            second_run.run_dir / filename
        ).read_text(encoding="utf-8")


def test_task_construction_preserves_requested_policy_and_seed_order() -> None:
    config = ExperimentRunConfig(
        experiment="baseline",
        policies=("least_loaded", "ucb"),
        seeds=(8, 3, 20),
        output_dir=Path("ignored"),
    )

    tasks = build_trial_tasks(config)
    assert len(tasks) == len(config.policies) * len(config.seeds)
    assert [
        (task.policy_id, task.seed, task.policy_order, task.seed_order)
        for task in tasks
    ] == [
        ("least_loaded", 8, 0, 0),
        ("least_loaded", 3, 0, 1),
        ("least_loaded", 20, 0, 2),
        ("ucb", 8, 1, 0),
        ("ucb", 3, 1, 1),
        ("ucb", 20, 1, 2),
    ]


@pytest.mark.parametrize("workers", [0, -1, True, 1.0, "2"])
def test_invalid_programmatic_worker_counts_are_rejected(workers: object) -> None:
    with pytest.raises(ValueError, match="workers must be an integer"):
        validate_worker_count(workers)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("experiment", "policy"),
    [
        ("baseline", "least_loaded"),
        ("regime_change", "queue_aware_ucb"),
        ("heterogeneous", "contextual_queue_aware_ucb"),
    ],
)
@requires_process_pool
def test_serial_and_parallel_csvs_match_for_each_experiment_family(
    tmp_path: Path, experiment: str, policy: str
) -> None:
    serial_directory = tmp_path / f"{experiment}-serial"
    parallel_directory = tmp_path / f"{experiment}-parallel"
    serial_config = ExperimentRunConfig(
        experiment=experiment,
        policies=(policy,),
        seeds=(8, 3),
        output_dir=serial_directory,
    )
    parallel_config = ExperimentRunConfig(
        experiment=experiment,
        policies=(policy,),
        seeds=(8, 3),
        output_dir=parallel_directory,
    )

    serial_run = run_configured_experiment(serial_config, workers=1)
    parallel_run = run_configured_experiment(parallel_config, workers=2)

    assert [trial.seed for trial in parallel_run.trials] == [8, 3]
    for filename in ("trial_metrics.csv", "summary_metrics.csv"):
        assert (serial_run.run_dir / filename).read_bytes() == (
            parallel_run.run_dir / filename
        ).read_bytes()


@requires_process_pool
def test_worker_count_does_not_change_configured_csvs(tmp_path: Path) -> None:
    output_parent = tmp_path / "runs"
    config = ExperimentRunConfig(
        experiment="baseline",
        policies=("ucb", "random"),
        seeds=(8, 3, 20),
        output_dir=output_parent,
    )
    completed_runs = {}
    for workers in (1, 2, 4):
        completed_runs[workers] = run_configured_experiment(
            config,
            workers=workers,
        )

    assert completed_runs[1].run_id != completed_runs[2].run_id
    assert completed_runs[1].run_dir != completed_runs[2].run_dir
    assert (completed_runs[1].run_dir / "config.json").read_bytes() == (
        completed_runs[2].run_dir / "config.json"
    ).read_bytes()

    for filename in ("trial_metrics.csv", "summary_metrics.csv"):
        serial_bytes = (completed_runs[1].run_dir / filename).read_bytes()
        assert serial_bytes == (completed_runs[2].run_dir / filename).read_bytes()
        assert serial_bytes == (completed_runs[4].run_dir / filename).read_bytes()


def test_restore_task_order_ignores_completion_order() -> None:
    config = ExperimentRunConfig(
        experiment="baseline",
        policies=("ucb", "random"),
        seeds=(8, 3),
        output_dir=Path("ignored"),
    )
    tasks = build_trial_tasks(config)
    completed_out_of_order = [
        _CompletedTrial(task=task, result=object())  # type: ignore[arg-type]
        for task in reversed(tasks)
    ]

    ordered = _restore_task_order(completed_out_of_order)

    assert [completed.task for completed in ordered] == list(tasks)


@requires_process_pool
def test_parallel_trial_failure_has_context_and_writes_no_partial_csv(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "failed"
    config = ExperimentRunConfig(
        experiment="baseline",
        policies=("not_a_policy",),
        seeds=(7,),
        output_dir=output_dir,
    )

    with pytest.raises(TrialExecutionError) as error:
        run_configured_experiment(config, workers=2)

    message = str(error.value)
    assert "experiment: baseline" in message
    assert "policy: not_a_policy" in message
    assert "seed: 7" in message
    assert list(output_dir.iterdir()) == []


@requires_process_pool
def test_module_entry_point_runs_parallel_trials_without_recursive_workers(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "module-run.json"
    config_path.write_text(
        json.dumps(
            {
                "experiment": "baseline",
                "policies": ["least_loaded"],
                "seeds": [7],
                "output_dir": str(tmp_path / "module-output"),
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "adaptive_resource_lab",
            "run",
            str(config_path),
            "--workers",
            "2",
        ],
        capture_output=True,
        cwd=Path(__file__).parents[1],
        encoding="utf-8",
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Completed 1 trials with 2 worker(s)" in completed.stdout


def _load_small_baseline_config(path: Path, output_dir: Path) -> ExperimentRunConfig:
    path.write_text(
        json.dumps(
            {
                "experiment": "baseline",
                "policies": ["least_loaded"],
                "seeds": [0, 1],
                "output_dir": str(output_dir),
            }
        ),
        encoding="utf-8",
    )
    return load_experiment_config(path)


def _rows_by_policy_and_seed(output_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    with (output_dir / "trial_metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {(row["policy"], row["seed"]): row for row in rows}
