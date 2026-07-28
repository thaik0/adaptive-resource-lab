from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from adaptive_resource_lab import baseline, heterogeneous, regime_change
from adaptive_resource_lab import cli
from adaptive_resource_lab.comparison import (
    IncompatibleRunsError,
    RunArtifactError,
    compare_runs,
    format_comparison,
    load_run,
)
from adaptive_resource_lab.policy_registry import policy_display_name


_EXPERIMENT_MODULES = {
    "baseline": baseline,
    "regime_change": regime_change,
    "heterogeneous": heterogeneous,
}


def write_completed_run(
    tmp_path: Path,
    name: str,
    *,
    experiment: str = "baseline",
    policies: Sequence[str] = ("least_loaded",),
    seeds: Sequence[int] = (0, 1),
    worker_count: int = 1,
    metadata_overrides: Mapping[str, Any] | None = None,
    summary_values: Mapping[str, Mapping[str, Any]] | None = None,
    trial_values: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> Path:
    """Build a minimal but schema-valid completed run without simulation work."""
    run_path = tmp_path / name
    run_path.mkdir()
    config = {
        "experiment": experiment,
        "policies": list(policies),
        "seeds": list(seeds),
        "output_dir": str(tmp_path / f"{name}-output"),
    }
    (run_path / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    metadata: dict[str, Any] = {
        "run_id": name,
        "experiment": experiment,
        "policies": list(policies),
        "seeds": list(seeds),
        "worker_count": worker_count,
        "trial_count": len(policies) * len(seeds),
        "started_at_utc": "2026-07-28T12:00:00Z",
        "completed_at_utc": "2026-07-28T12:00:01Z",
        "elapsed_seconds": 1.0,
        "python_version": "3.11.0",
        "platform": "test-platform",
        "git_commit": "a" * 40,
        "git_dirty": False,
    }
    metadata.update(metadata_overrides or {})
    (run_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    module = _EXPERIMENT_MODULES[experiment]
    trial_rows: list[dict[str, Any]] = []
    for policy in policies:
        for trial, seed in enumerate(seeds):
            row: dict[str, Any] = {
                "policy": policy_display_name(policy),
                "trial": trial,
                "seed": seed,
            }
            row.update({field: 1.0 for field in module.NUMERIC_TRIAL_FIELDS})
            row.update((trial_values or {}).get((policy, seed), {}))
            trial_rows.append(row)
    _write_csv(run_path / "trial_metrics.csv", module.TRIAL_FIELDNAMES, trial_rows)

    summary_rows: list[dict[str, Any]] = []
    for policy in policies:
        row = {"policy": policy_display_name(policy)}
        row.update({field: 1.0 for field in module.SUMMARY_FIELDNAMES[1:]})
        row.update((summary_values or {}).get(policy, {}))
        summary_rows.append(row)
    _write_csv(run_path / "summary_metrics.csv", module.SUMMARY_FIELDNAMES, summary_rows)
    return run_path


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metric_by_column(result: object, policy: str, column: str) -> object:
    policy_result = next(
        item for item in result.policy_comparisons if item.policy == policy  # type: ignore[attr-defined]
    )
    return next(metric for metric in policy_result.metrics if metric.column == column)


def _paired_metric_by_column(result: object, policy: str, column: str) -> object:
    policy_result = next(
        item for item in result.policy_comparisons if item.policy == policy  # type: ignore[attr-defined]
    )
    return next(
        metric for metric in policy_result.paired_metrics if metric.column == column
    )


def test_valid_run_loads_an_immutable_artifact_view(tmp_path: Path) -> None:
    run_path = write_completed_run(tmp_path, "valid")

    loaded = load_run(run_path)

    assert loaded.path == run_path
    assert loaded.run_id == "valid"
    assert loaded.config.policies == ("least_loaded",)
    assert [(row["policy"], row["seed"]) for row in loaded.trial_rows] == [
        ("Least Loaded", "0"),
        ("Least Loaded", "1"),
    ]
    with pytest.raises(TypeError):
        loaded.metadata["run_id"] = "mutated"  # type: ignore[index]


def test_missing_run_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(RunArtifactError, match="Run directory not found"):
        load_run(tmp_path / "missing")


@pytest.mark.parametrize(
    "filename",
    ("config.json", "metadata.json", "trial_metrics.csv", "summary_metrics.csv"),
)
def test_missing_required_artifacts_are_rejected(tmp_path: Path, filename: str) -> None:
    run_path = write_completed_run(tmp_path, f"missing-{filename}")
    (run_path / filename).unlink()

    with pytest.raises(RunArtifactError, match=filename):
        load_run(run_path)


def test_malformed_json_config_metadata_and_csv_are_rejected(tmp_path: Path) -> None:
    invalid_json = write_completed_run(tmp_path, "invalid-json")
    (invalid_json / "config.json").write_text("{", encoding="utf-8")
    with pytest.raises(RunArtifactError, match="Invalid JSON"):
        load_run(invalid_json)

    malformed_config = write_completed_run(tmp_path, "malformed-config")
    config_path = malformed_config / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["seeds"] = []
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RunArtifactError, match="Malformed config snapshot"):
        load_run(malformed_config)

    malformed_metadata = write_completed_run(tmp_path, "malformed-metadata")
    metadata_path = malformed_metadata / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["seeds"] = [True, 1]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RunArtifactError, match="'seeds' must be a list of integers"):
        load_run(malformed_metadata)

    invalid_csv = write_completed_run(tmp_path, "invalid-csv")
    trial_path = invalid_csv / "trial_metrics.csv"
    contents = trial_path.read_text(encoding="utf-8")
    trial_path.write_text(contents.replace("policy", "unexpected", 1), encoding="utf-8")
    with pytest.raises(RunArtifactError, match="Invalid CSV header"):
        load_run(invalid_csv)


def test_compatible_runs_ignore_execution_only_differences(tmp_path: Path) -> None:
    run_a = write_completed_run(tmp_path, "serial", worker_count=1)
    run_b = write_completed_run(
        tmp_path,
        "parallel",
        worker_count=4,
        metadata_overrides={"elapsed_seconds": 0.25},
    )

    result = compare_runs(load_run(run_a), load_run(run_b))

    assert result.experiment == "baseline"
    assert result.warnings == ()
    assert result.scientific_outputs_identical is True
    assert "Scientific outputs are identical." in format_comparison(result)


def test_provenance_differences_produce_warnings_without_blocking_comparison(
    tmp_path: Path,
) -> None:
    run_a = write_completed_run(tmp_path, "clean")
    run_b = write_completed_run(
        tmp_path,
        "dirty",
        metadata_overrides={"git_commit": "b" * 40, "git_dirty": True},
    )

    result = compare_runs(load_run(run_a), load_run(run_b))

    assert any("Git commits differ" in warning for warning in result.warnings)
    assert any("dirty working tree" in warning for warning in result.warnings)


def test_different_experiment_families_are_incompatible(tmp_path: Path) -> None:
    baseline_run = write_completed_run(tmp_path, "baseline")
    heterogeneous_run = write_completed_run(
        tmp_path,
        "heterogeneous",
        experiment="heterogeneous",
        policies=("least_loaded",),
    )

    with pytest.raises(IncompatibleRunsError, match="different experiment families"):
        compare_runs(load_run(baseline_run), load_run(heterogeneous_run))


def test_policy_overlap_preserves_run_a_order_and_reports_unique_policies(
    tmp_path: Path,
) -> None:
    run_a = write_completed_run(
        tmp_path,
        "first",
        policies=("ucb", "random"),
    )
    run_b = write_completed_run(
        tmp_path,
        "second",
        policies=("random", "ucb", "least_loaded"),
    )

    result = compare_runs(load_run(run_a), load_run(run_b))

    assert result.common_policies == ("UCB", "Random")
    assert result.policies_only_a == ()
    assert result.policies_only_b == ("Least Loaded",)
    assert any("Policy sets differ" in warning for warning in result.warnings)


def test_seed_pairing_uses_seed_identity_not_csv_position(tmp_path: Path) -> None:
    run_a = write_completed_run(
        tmp_path,
        "seed-a",
        policies=("ucb",),
        seeds=(8, 3, 20),
        trial_values={
            ("ucb", 8): {
                "mean_total_latency": 10.0,
                "p95_total_latency": 100.0,
                "mean_queue_delay": 4.0,
            },
            ("ucb", 3): {
                "mean_total_latency": 20.0,
                "p95_total_latency": 200.0,
                "mean_queue_delay": 8.0,
            },
        },
    )
    run_b = write_completed_run(
        tmp_path,
        "seed-b",
        policies=("ucb",),
        seeds=(3, 8, 30),
        trial_values={
            ("ucb", 8): {
                "mean_total_latency": 7.0,
                "p95_total_latency": 70.0,
                "mean_queue_delay": 2.0,
            },
            ("ucb", 3): {
                "mean_total_latency": 26.0,
                "p95_total_latency": 260.0,
                "mean_queue_delay": 10.0,
            },
        },
    )
    trial_path = run_b / "trial_metrics.csv"
    with trial_path.open(newline="", encoding="utf-8") as input_file:
        rows = list(csv.DictReader(input_file))
    _write_csv(
        trial_path,
        _EXPERIMENT_MODULES["baseline"].TRIAL_FIELDNAMES,
        list(reversed(rows)),
    )

    result = compare_runs(load_run(run_a), load_run(run_b))
    policy_result = result.policy_comparisons[0]

    assert policy_result.shared_seeds == (8, 3)
    assert policy_result.seeds_only_a == (20,)
    assert policy_result.seeds_only_b == (30,)
    latency_delta = _paired_metric_by_column(result, "UCB", "mean_total_latency")
    assert latency_delta.mean_delta == pytest.approx(1.5)
    assert any("Seed sets differ" in warning for warning in result.warnings)


def test_no_shared_seed_has_no_paired_metrics(tmp_path: Path) -> None:
    run_a = write_completed_run(tmp_path, "no-shared-a", seeds=(0,))
    run_b = write_completed_run(tmp_path, "no-shared-b", seeds=(1,))

    result = compare_runs(load_run(run_a), load_run(run_b))
    policy_result = result.policy_comparisons[0]

    assert policy_result.shared_seeds == ()
    assert policy_result.paired_metrics == ()
    assert "Paired trials: 0" in format_comparison(result)


def test_summary_metric_deltas_handle_rates_and_zero_baselines(tmp_path: Path) -> None:
    run_a = write_completed_run(
        tmp_path,
        "metrics-a",
        policies=("ucb",),
        summary_values={
            "ucb": {
                "mean_total_latency_mean": 10.0,
                "failure_rate_mean": 0.0,
            }
        },
    )
    run_b = write_completed_run(
        tmp_path,
        "metrics-b",
        policies=("ucb",),
        summary_values={
            "ucb": {
                "mean_total_latency_mean": 8.0,
                "failure_rate_mean": 0.1,
            }
        },
    )

    result = compare_runs(load_run(run_a), load_run(run_b))
    latency = _metric_by_column(result, "UCB", "mean_total_latency_mean")
    failure_rate = _metric_by_column(result, "UCB", "failure_rate_mean")

    assert latency.absolute_delta == pytest.approx(-2.0)
    assert latency.relative_change_pct == pytest.approx(-20.0)
    assert latency.direction == "lower"
    assert failure_rate.percentage_point_delta == pytest.approx(10.0)
    assert failure_rate.relative_change_pct is None
    report = format_comparison(result)
    assert "better" in report
    assert "+10.00 pp" in report
    assert "n/a (Run A is 0)" in report


def test_heterogeneous_comparison_includes_workload_specific_metrics(tmp_path: Path) -> None:
    run_a = write_completed_run(
        tmp_path,
        "heterogeneous-a",
        experiment="heterogeneous",
        policies=("contextual_queue_aware_ucb",),
        summary_values={
            "contextual_queue_aware_ucb": {"small_mean_latency_mean": 2.0}
        },
    )
    run_b = write_completed_run(
        tmp_path,
        "heterogeneous-b",
        experiment="heterogeneous",
        policies=("contextual_queue_aware_ucb",),
        summary_values={
            "contextual_queue_aware_ucb": {"small_mean_latency_mean": 1.5}
        },
    )

    result = compare_runs(load_run(run_a), load_run(run_b))
    small_latency = _metric_by_column(
        result, "Contextual Queue-Aware UCB", "small_mean_latency_mean"
    )

    assert small_latency.absolute_delta == pytest.approx(-0.5)


def test_comparison_never_changes_input_run_directories(tmp_path: Path) -> None:
    run_a = write_completed_run(tmp_path, "read-only-a")
    run_b = write_completed_run(tmp_path, "read-only-b")
    before = {
        path: path.read_bytes()
        for run_path in (run_a, run_b)
        for path in run_path.iterdir()
        if path.is_file()
    }

    compare_runs(load_run(run_a), load_run(run_b))

    assert {
        path: path.read_bytes()
        for run_path in (run_a, run_b)
        for path in run_path.iterdir()
        if path.is_file()
    } == before


@pytest.mark.parametrize(
    "command_prefix",
    (
        pytest.param(("arl",), id="console-script"),
        pytest.param((sys.executable, "-m", "adaptive_resource_lab"), id="module"),
    ),
)
def test_console_and_module_compare_commands_succeed(
    tmp_path: Path, command_prefix: tuple[str, ...]
) -> None:
    if command_prefix == ("arl",) and shutil.which("arl") is None:
        pytest.skip("console script is unavailable in this test environment")
    run_a = write_completed_run(tmp_path, "cli-a")
    run_b = write_completed_run(tmp_path, "cli-b", worker_count=2)

    completed = subprocess.run(
        [*command_prefix, "compare", str(run_a), str(run_b)],
        capture_output=True,
        cwd=Path(__file__).parents[1],
        encoding="utf-8",
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Comparing:" in completed.stdout
    assert "Scientific outputs are identical." in completed.stdout


def test_malformed_compare_command_exits_with_a_readable_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    valid_run = write_completed_run(tmp_path, "valid-cli-run")

    with pytest.raises(SystemExit) as error:
        cli.main(["compare", str(tmp_path / "missing"), str(valid_run)])

    assert error.value.code != 0
    assert "Run directory not found" in capsys.readouterr().err
