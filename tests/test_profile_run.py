from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from adaptive_resource_lab.benchmark import build_benchmark_trial_tasks
from adaptive_resource_lab.profile_run import (
    ProfileConfigurationError,
    run_profile,
)
from adaptive_resource_lab.runner import execute_trial_tasks


def test_profile_writes_raw_and_text_artifacts_and_preserves_trial_results(
    tmp_path: Path,
) -> None:
    request_count = 12
    trial_count = 2
    normal_results = tuple(
        execute_trial_tasks(
            build_benchmark_trial_tasks(request_count, trial_count), workers=1
        )
    )

    result = run_profile(
        request_count=request_count,
        trial_count=trial_count,
        output_directory=tmp_path / "profiles",
        print_output=False,
    )

    assert result.elapsed_seconds > 0.0
    assert result.worker_count == 1
    assert result.trial_results == normal_results
    assert result.raw_profile_path.is_file()
    assert result.text_summary_path.is_file()
    text_summary = result.text_summary_path.read_text(encoding="utf-8")
    assert "Top functions by cumulative time" in text_summary
    assert "Top functions by total/self time" in text_summary
    assert "Project-owned functions by cumulative time" in text_summary
    assert "Project-owned functions by call count" in text_summary
    assert "simulator.py" in text_summary


def test_profile_can_target_a_larger_deterministic_server_pool(tmp_path: Path) -> None:
    result = run_profile(
        request_count=12,
        trial_count=1,
        server_count=5,
        output_directory=tmp_path / "profiles",
        print_output=False,
    )

    assert result.server_count == 5
    assert result.raw_profile_path.name == "heterogeneous_12_1_5_servers.prof"
    assert result.text_summary_path.name == "heterogeneous_12_1_5_servers.txt"
    assert "Servers: 5" in result.text_summary_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("request_count", "trial_count", "message"),
    [
        (0, 1, "request count"),
        (13, 1, "divisible by three"),
        (12, 0, "trial count"),
    ],
)
def test_profile_rejects_invalid_workloads(
    tmp_path: Path, request_count: int, trial_count: int, message: str
) -> None:
    with pytest.raises(ProfileConfigurationError, match=message):
        run_profile(
            request_count=request_count,
            trial_count=trial_count,
            output_directory=tmp_path,
            print_output=False,
        )


def test_profile_rejects_nonpositive_server_counts(tmp_path: Path) -> None:
    with pytest.raises(ProfileConfigurationError, match="server count"):
        run_profile(
            request_count=12,
            trial_count=1,
            server_count=0,
            output_directory=tmp_path,
            print_output=False,
        )


def test_module_entry_point_runs_profile_with_small_workload(tmp_path: Path) -> None:
    source_directory = Path(__file__).parents[1] / "src"
    environment = os.environ | {"PYTHONPATH": str(source_directory)}
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "adaptive_resource_lab",
            "profile",
            "--requests",
            "12",
            "--trials",
            "1",
        ],
        capture_output=True,
        cwd=tmp_path,
        encoding="utf-8",
        env=environment,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Profile complete." in completed.stdout
    assert (tmp_path / "profiles" / "heterogeneous_12_1.prof").is_file()
    assert (tmp_path / "profiles" / "heterogeneous_12_1.txt").is_file()
