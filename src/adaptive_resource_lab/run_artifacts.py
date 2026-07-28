"""Local, self-contained artifact directories for configured experiment runs."""

from __future__ import annotations

import json
import platform
import secrets
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ExperimentRunConfig


@dataclass(frozen=True)
class StagedRunDirectory:
    """A temporary run directory that can be atomically published on success."""

    run_id: str
    temporary_dir: Path
    final_dir: Path

    def publish(self) -> Path:
        """Atomically rename the completed temporary directory into place."""
        self.temporary_dir.replace(self.final_dir)
        return self.final_dir

    def cleanup(self) -> None:
        """Best-effort removal of an unpublished temporary directory."""
        try:
            shutil.rmtree(self.temporary_dir)
        except OSError as error:
            warnings.warn(
                f"could not remove temporary run directory {self.temporary_dir}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )


def generate_run_id(experiment: str) -> str:
    """Return a readable, filesystem-safe, locally unique run identifier."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_experiment = "".join(
        character
        if character.isascii() and (character.isalnum() or character == "-")
        else "-"
        for character in experiment
    ).strip("-") or "experiment"
    return f"{timestamp}_{safe_experiment}_{secrets.token_hex(4)}"


def stage_run_directory(output_parent: Path, experiment: str) -> StagedRunDirectory:
    """Create an unpublished directory below ``output_parent`` for one run."""
    parent = Path(output_parent)
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        run_id = generate_run_id(experiment)
        final_dir = parent / run_id
        if final_dir.exists():
            continue
        temporary_dir = Path(
            tempfile.mkdtemp(prefix=f".tmp-{run_id}-", dir=parent)
        )
        return StagedRunDirectory(
            run_id=run_id,
            temporary_dir=temporary_dir,
            final_dir=final_dir,
        )
    raise RuntimeError("could not create a unique run directory")


def write_config_snapshot(config: ExperimentRunConfig, path: Path) -> None:
    """Write the normalized, validated configuration that is actually executed."""
    _write_json(
        path,
        {
            "experiment": config.experiment,
            "policies": list(config.policies),
            "seeds": list(config.seeds),
            "output_dir": str(config.output_dir),
        },
    )


def write_metadata(
    path: Path,
    *,
    run_id: str,
    config: ExperimentRunConfig,
    worker_count: int,
    trial_count: int,
    started_at_utc: str,
    completed_at_utc: str,
    elapsed_seconds: float,
    git_commit: str | None,
    git_dirty: bool | None,
) -> None:
    """Write concise execution provenance without personal machine details."""
    _write_json(
        path,
        {
            "run_id": run_id,
            "experiment": config.experiment,
            "policies": list(config.policies),
            "seeds": list(config.seeds),
            "worker_count": worker_count,
            "trial_count": trial_count,
            "started_at_utc": started_at_utc,
            "completed_at_utc": completed_at_utc,
            "elapsed_seconds": elapsed_seconds,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
    )


def utc_timestamp() -> str:
    """Return a timezone-aware UTC timestamp in ISO 8601 ``Z`` notation."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def collect_git_provenance() -> tuple[str | None, bool | None]:
    """Return commit and dirty state, tolerating a missing Git executable or repo."""
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit_result.stdout.strip(), bool(status_result.stdout.strip())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one readable, stable UTF-8 JSON document."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
