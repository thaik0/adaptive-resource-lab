from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from adaptive_resource_lab.config import ExperimentRunConfig, load_experiment_config
from adaptive_resource_lab.runner import run_configured_experiment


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
def test_dispatches_each_experiment_to_the_requested_output_directory(
    tmp_path: Path,
    experiment: str,
    policy: str,
    expected_display_name: str,
) -> None:
    output_dir = tmp_path / experiment
    result = run_configured_experiment(
        ExperimentRunConfig(
            experiment=experiment,
            policies=(policy,),
            seeds=(7,),
            output_dir=output_dir,
        )
    )

    assert len(result.trials) == 1
    assert len(result.summaries) == 1
    assert result.trials[0].policy == expected_display_name
    assert result.trials[0].seed == 7
    for filename in ("trial_metrics.csv", "summary_metrics.csv"):
        assert (output_dir / filename).is_file()


def test_selected_policy_and_seed_order_are_preserved(tmp_path: Path) -> None:
    output_dir = tmp_path / "subset"
    result = run_configured_experiment(
        ExperimentRunConfig(
            experiment="baseline",
            policies=("ucb", "random"),
            seeds=(9, 2),
            output_dir=output_dir,
        )
    )

    assert [(trial.policy, trial.seed) for trial in result.trials] == [
        ("UCB", 9),
        ("UCB", 2),
        ("Random", 9),
        ("Random", 2),
    ]
    with (output_dir / "trial_metrics.csv").open(newline="", encoding="utf-8") as file:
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
    first_result = run_configured_experiment(
        ExperimentRunConfig(
            experiment="baseline",
            policies=("random", "least_loaded"),
            seeds=(0,),
            output_dir=first_directory,
        )
    )
    second_result = run_configured_experiment(
        ExperimentRunConfig(
            experiment="baseline",
            policies=("least_loaded", "random"),
            seeds=(0,),
            output_dir=second_directory,
        )
    )

    assert [(trial.policy, trial.seed) for trial in first_result.trials] == [
        ("Random", 0),
        ("Least Loaded", 0),
    ]
    assert [(trial.policy, trial.seed) for trial in second_result.trials] == [
        ("Least Loaded", 0),
        ("Random", 0),
    ]
    assert _rows_by_policy_and_seed(first_directory) == _rows_by_policy_and_seed(
        second_directory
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

    run_configured_experiment(first_config)
    run_configured_experiment(second_config)

    for filename in ("trial_metrics.csv", "summary_metrics.csv"):
        assert (first_directory / filename).read_text(encoding="utf-8") == (
            second_directory / filename
        ).read_text(encoding="utf-8")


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
