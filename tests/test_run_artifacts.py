from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from adaptive_resource_lab.config import ExperimentRunConfig, load_experiment_config
from adaptive_resource_lab import run_artifacts
from adaptive_resource_lab.run_artifacts import collect_git_provenance, generate_run_id
from adaptive_resource_lab.runner import TrialExecutionError, run_configured_experiment


def test_generated_run_ids_are_readable_safe_and_distinct() -> None:
    first = generate_run_id("heterogeneous")
    second = generate_run_id("heterogeneous")

    assert re.fullmatch(r"\d{8}T\d{6}Z_heterogeneous_[0-9a-f]{8}", first)
    assert second != first
    assert "/" not in generate_run_id("not/a valid experiment")


def test_missing_git_metadata_is_tolerated(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_git(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_artifacts.subprocess, "run", missing_git)

    assert collect_git_provenance() == (None, None)


def test_successful_run_publishes_a_complete_self_contained_directory(
    tmp_path: Path,
) -> None:
    output_parent = tmp_path / "runs"
    config = ExperimentRunConfig(
        experiment="baseline",
        policies=("least_loaded",),
        seeds=(0, 3),
        output_dir=output_parent,
    )

    completed_run = run_configured_experiment(config)

    assert completed_run.run_dir.parent == output_parent
    assert list(output_parent.iterdir()) == [completed_run.run_dir]
    assert not any(path.name.startswith(".tmp-") for path in output_parent.iterdir())
    assert {
        path.name for path in completed_run.run_dir.iterdir()
    } == {
        "config.json",
        "metadata.json",
        "trial_metrics.csv",
        "summary_metrics.csv",
        "plots",
    }
    assert {
        path.name for path in (completed_run.run_dir / "plots").iterdir()
    } == {
        "mean_latency.png",
        "p95_latency.png",
        "mean_queue_delay.png",
        "mean_cost.png",
        "server_usage.png",
    }


def test_config_snapshot_and_metadata_record_the_validated_execution(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "experiment": "baseline",
                "policies": ["ucb", "random"],
                "seeds": [3, 0],
                "output_dir": str(tmp_path / "runs"),
            }
        ),
        encoding="utf-8",
    )
    config = load_experiment_config(source_path)

    completed_run = run_configured_experiment(config, workers=1)
    snapshot_path = completed_run.run_dir / "config.json"
    snapshot_before = snapshot_path.read_bytes()
    snapshot = json.loads(snapshot_before)
    metadata = json.loads(
        (completed_run.run_dir / "metadata.json").read_text(encoding="utf-8")
    )

    source_path.write_text("{}", encoding="utf-8")

    assert json.loads(snapshot_path.read_text(encoding="utf-8")) == snapshot
    assert snapshot == {
        "experiment": "baseline",
        "policies": ["ucb", "random"],
        "seeds": [3, 0],
        "output_dir": str(tmp_path / "runs"),
    }
    assert snapshot_path.read_bytes() == snapshot_before

    expected_metadata_fields = {
        "run_id",
        "experiment",
        "policies",
        "seeds",
        "worker_count",
        "trial_count",
        "started_at_utc",
        "completed_at_utc",
        "elapsed_seconds",
        "python_version",
        "platform",
        "git_commit",
        "git_dirty",
    }
    assert set(metadata) == expected_metadata_fields
    assert metadata["run_id"] == completed_run.run_id
    assert metadata["experiment"] == "baseline"
    assert metadata["policies"] == ["ucb", "random"]
    assert metadata["seeds"] == [3, 0]
    assert metadata["worker_count"] == 1
    assert metadata["trial_count"] == 4
    assert metadata["elapsed_seconds"] >= 0.0
    assert not {
        "username",
        "hostname",
        "home_directory",
        "repository_path",
        "ip_address",
        "environment",
    } & set(metadata)
    for field_name in ("started_at_utc", "completed_at_utc"):
        timestamp = datetime.fromisoformat(metadata[field_name].replace("Z", "+00:00"))
        assert timestamp.tzinfo is not None
        assert timestamp.utcoffset() == timezone.utc.utcoffset(timestamp)


def test_failed_trial_is_not_published_and_cleans_up_its_temporary_directory(
    tmp_path: Path,
) -> None:
    output_parent = tmp_path / "runs"
    config = ExperimentRunConfig(
        experiment="baseline",
        policies=("not_a_policy",),
        seeds=(0,),
        output_dir=output_parent,
    )

    with pytest.raises(TrialExecutionError, match="policy: not_a_policy"):
        run_configured_experiment(config)

    assert output_parent.is_dir()
    assert list(output_parent.iterdir()) == []
