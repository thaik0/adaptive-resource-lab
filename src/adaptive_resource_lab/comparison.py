"""Read-only comparison of completed config-driven experiment runs.

This module deliberately treats a published run directory as a historical
record.  It validates the four required artifacts while loading them and keeps
all derived comparison data in memory; it never writes to either run.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from . import baseline, heterogeneous, regime_change
from .config import ConfigurationError, ExperimentRunConfig, load_experiment_config
from .policy_registry import policy_display_name


REQUIRED_RUN_ARTIFACTS = (
    "config.json",
    "metadata.json",
    "trial_metrics.csv",
    "summary_metrics.csv",
)


class RunArtifactError(ValueError):
    """Raised when a purported completed run is missing or malformed."""


class IncompatibleRunsError(ValueError):
    """Raised when two valid runs cannot be scientifically compared."""


@dataclass(frozen=True)
class LoadedRun:
    """Validated, immutable in-memory view of one completed run directory."""

    path: Path
    config: ExperimentRunConfig
    metadata: Mapping[str, Any]
    trial_rows: tuple[Mapping[str, str], ...]
    summary_rows: tuple[Mapping[str, str], ...]
    trial_csv_bytes: bytes
    summary_csv_bytes: bytes

    @property
    def run_id(self) -> str:
        """Return the validated run identifier from execution metadata."""
        return self.metadata["run_id"]


@dataclass(frozen=True)
class MetricComparison:
    """One summary metric's Run B minus Run A comparison."""

    column: str
    label: str
    value_a: float
    value_b: float
    absolute_delta: float
    relative_change_pct: float | None
    percentage_point_delta: float | None
    direction: str | None


@dataclass(frozen=True)
class PairedMetricDelta:
    """Mean Run B minus Run A delta for one explicitly seed-paired metric."""

    column: str
    label: str
    mean_delta: float


@dataclass(frozen=True)
class PolicyComparison:
    """Summary and trial-pairing information for one common policy."""

    policy: str
    metrics: tuple[MetricComparison, ...]
    shared_seeds: tuple[int, ...]
    seeds_only_a: tuple[int, ...]
    seeds_only_b: tuple[int, ...]
    paired_metrics: tuple[PairedMetricDelta, ...]


@dataclass(frozen=True)
class ComparisonResult:
    """Complete, derived comparison of two compatible historical runs."""

    run_a: LoadedRun
    run_b: LoadedRun
    experiment: str
    warnings: tuple[str, ...]
    common_policies: tuple[str, ...]
    policies_only_a: tuple[str, ...]
    policies_only_b: tuple[str, ...]
    policy_comparisons: tuple[PolicyComparison, ...]
    scientific_outputs_identical: bool


_EXPERIMENT_MODULES = {
    "baseline": baseline,
    "regime_change": regime_change,
    "heterogeneous": heterogeneous,
}

# The console report intentionally focuses on outcome measures, instead of
# duplicating every aggregation detail (standard deviations and routing counts
# remain available in the source summary CSVs).
_SUMMARY_METRICS: dict[str, tuple[tuple[str, str], ...]] = {
    "baseline": (
        ("mean_total_latency_mean", "Mean latency"),
        ("p95_total_latency_mean", "p95 latency"),
        ("mean_queue_delay_mean", "Queue delay"),
        ("failure_rate_mean", "Failure rate"),
        ("mean_cost_per_request_mean", "Mean cost/request"),
        ("total_cost_mean", "Total cost"),
    ),
    "regime_change": (
        ("overall_mean_latency_mean", "Overall mean latency"),
        ("overall_p95_latency_mean", "Overall p95 latency"),
        ("overall_mean_queue_delay_mean", "Overall queue delay"),
        ("overall_failure_rate_mean", "Overall failure rate"),
        ("overall_mean_cost_mean", "Overall mean cost"),
        ("pre_change_mean_latency_mean", "Pre-change mean latency"),
        ("pre_change_p95_latency_mean", "Pre-change p95 latency"),
        ("pre_change_mean_queue_delay_mean", "Pre-change queue delay"),
        ("pre_change_failure_rate_mean", "Pre-change failure rate"),
        ("post_change_mean_latency_mean", "Post-change mean latency"),
        ("post_change_p95_latency_mean", "Post-change p95 latency"),
        ("post_change_mean_queue_delay_mean", "Post-change queue delay"),
        ("post_change_failure_rate_mean", "Post-change failure rate"),
    ),
    "heterogeneous": (
        ("mean_total_latency_mean", "Mean latency"),
        ("p95_total_latency_mean", "p95 latency"),
        ("mean_queue_delay_mean", "Queue delay"),
        ("failure_rate_mean", "Failure rate"),
        ("mean_cost_per_request_mean", "Mean cost/request"),
        ("total_cost_mean", "Total cost"),
        ("small_mean_latency_mean", "SMALL mean latency"),
        ("small_p95_latency_mean", "SMALL p95 latency"),
        ("small_mean_queue_delay_mean", "SMALL queue delay"),
        ("medium_mean_latency_mean", "MEDIUM mean latency"),
        ("medium_p95_latency_mean", "MEDIUM p95 latency"),
        ("medium_mean_queue_delay_mean", "MEDIUM queue delay"),
        ("large_mean_latency_mean", "LARGE mean latency"),
        ("large_p95_latency_mean", "LARGE p95 latency"),
        ("large_mean_queue_delay_mean", "LARGE queue delay"),
    ),
}

_PAIRED_METRICS: dict[str, tuple[tuple[str, str], ...]] = {
    "baseline": (
        ("mean_total_latency", "Mean latency"),
        ("p95_total_latency", "p95 latency"),
        ("mean_queue_delay", "Queue delay"),
    ),
    "regime_change": (
        ("overall_mean_latency", "Overall mean latency"),
        ("overall_p95_latency", "Overall p95 latency"),
        ("overall_mean_queue_delay", "Overall queue delay"),
    ),
    "heterogeneous": (
        ("mean_total_latency", "Mean latency"),
        ("p95_total_latency", "p95 latency"),
        ("mean_queue_delay", "Queue delay"),
    ),
}


def load_run(path: Path) -> LoadedRun:
    """Load and validate all required artifacts from one completed run.

    Plots are intentionally not required: they are presentation artifacts and
    comparison derives its results from the authoritative JSON and CSV files.
    """
    run_path = Path(path)
    if not run_path.exists():
        raise RunArtifactError(f"Run directory not found: {run_path}")
    if not run_path.is_dir():
        raise RunArtifactError(f"Run path is not a directory: {run_path}")

    missing = [
        filename
        for filename in REQUIRED_RUN_ARTIFACTS
        if not (run_path / filename).is_file()
    ]
    if missing:
        raise RunArtifactError(
            f"Run directory {run_path} is missing required artifact(s): "
            + ", ".join(missing)
        )

    config_path = run_path / "config.json"
    try:
        config = load_experiment_config(config_path)
    except ConfigurationError as error:
        raise RunArtifactError(
            f"Malformed config snapshot {config_path}: {error}"
        ) from error

    metadata_path = run_path / "metadata.json"
    metadata = _load_json_object(metadata_path, "metadata")
    _validate_metadata(metadata, config, metadata_path)

    trial_path = run_path / "trial_metrics.csv"
    summary_path = run_path / "summary_metrics.csv"
    trial_bytes, trial_rows = _load_csv(
        trial_path, tuple(_EXPERIMENT_MODULES[config.experiment].TRIAL_FIELDNAMES)
    )
    summary_bytes, summary_rows = _load_csv(
        summary_path, tuple(_EXPERIMENT_MODULES[config.experiment].SUMMARY_FIELDNAMES)
    )
    _validate_trial_rows(trial_rows, config, trial_path)
    _validate_summary_rows(summary_rows, config, summary_path)

    return LoadedRun(
        path=run_path,
        config=config,
        metadata=_freeze_json(metadata),
        trial_rows=tuple(MappingProxyType(dict(row)) for row in trial_rows),
        summary_rows=tuple(MappingProxyType(dict(row)) for row in summary_rows),
        trial_csv_bytes=trial_bytes,
        summary_csv_bytes=summary_bytes,
    )


def compare_runs(run_a: LoadedRun, run_b: LoadedRun) -> ComparisonResult:
    """Compare two validated runs without altering either source directory."""
    if run_a.config.experiment != run_b.config.experiment:
        raise IncompatibleRunsError(
            "Runs use different experiment families "
            f"({run_a.config.experiment} vs {run_b.config.experiment}). "
            "Direct scientific comparison requires matching experiment families."
        )

    experiment = run_a.config.experiment
    policies_a = _display_policies(run_a.config)
    policies_b = _display_policies(run_b.config)
    policy_set_b = set(policies_b)
    common_policies = tuple(policy for policy in policies_a if policy in policy_set_b)
    policy_set_a = set(policies_a)
    policies_only_a = tuple(policy for policy in policies_a if policy not in policy_set_b)
    policies_only_b = tuple(policy for policy in policies_b if policy not in policy_set_a)

    summary_a = _rows_by_policy(run_a.summary_rows)
    summary_b = _rows_by_policy(run_b.summary_rows)
    trials_a = _trial_rows_by_policy_and_seed(run_a.trial_rows)
    trials_b = _trial_rows_by_policy_and_seed(run_b.trial_rows)
    policy_comparisons = tuple(
        _compare_policy(
            policy,
            experiment,
            summary_a[policy],
            summary_b[policy],
            trials_a,
            trials_b,
            run_a.config.seeds,
            run_b.config.seeds,
        )
        for policy in common_policies
    )

    return ComparisonResult(
        run_a=run_a,
        run_b=run_b,
        experiment=experiment,
        warnings=_comparison_warnings(run_a, run_b),
        common_policies=common_policies,
        policies_only_a=policies_only_a,
        policies_only_b=policies_only_b,
        policy_comparisons=policy_comparisons,
        scientific_outputs_identical=(
            run_a.config.policies == run_b.config.policies
            and run_a.config.seeds == run_b.config.seeds
            and run_a.trial_csv_bytes == run_b.trial_csv_bytes
            and run_a.summary_csv_bytes == run_b.summary_csv_bytes
        ),
    )


def format_comparison(result: ComparisonResult) -> str:
    """Format a concise, dependency-free comparison report for the console."""
    run_a = result.run_a
    run_b = result.run_b
    lines = [
        "Comparing:",
        f"A: {run_a.run_id}",
        f"B: {run_b.run_id}",
        "",
        "Run A",
        f"  id: {run_a.run_id}",
        f"  experiment: {result.experiment}",
        f"  commit: {_format_commit(run_a.metadata['git_commit'])}",
        f"  workers: {run_a.metadata['worker_count']}",
        "Run B",
        f"  id: {run_b.run_id}",
        f"  experiment: {result.experiment}",
        f"  commit: {_format_commit(run_b.metadata['git_commit'])}",
        f"  workers: {run_b.metadata['worker_count']}",
        "",
        f"Experiment: {result.experiment}",
    ]

    if result.scientific_outputs_identical:
        lines.extend(("", "Scientific outputs are identical."))

    if result.warnings:
        lines.extend(("", "Warnings:"))
        lines.extend(f"- {warning}" for warning in result.warnings)

    lines.extend(("", "Common policies:"))
    if result.common_policies:
        lines.extend(f"- {policy}" for policy in result.common_policies)
    else:
        lines.append("- none")

    if result.policies_only_a:
        lines.extend(("", "Policies only in Run A:"))
        lines.extend(f"- {policy}" for policy in result.policies_only_a)
    if result.policies_only_b:
        lines.extend(("", "Policies only in Run B:"))
        lines.extend(f"- {policy}" for policy in result.policies_only_b)

    for policy_result in result.policy_comparisons:
        lines.extend(("", policy_result.policy, _metric_table_header()))
        lines.extend(_format_metric(metric) for metric in policy_result.metrics)
        lines.extend(
            (
                "",
                f"Paired trials: {len(policy_result.shared_seeds)}",
                "Shared seeds: " + _format_seed_list(policy_result.shared_seeds),
                "Seeds only in A: " + _format_seed_list(policy_result.seeds_only_a),
                "Seeds only in B: " + _format_seed_list(policy_result.seeds_only_b),
            )
        )
        if policy_result.paired_metrics:
            lines.append("Mean paired deltas (Run B - Run A):")
            lines.extend(
                f"  {metric.label}: {_format_number(metric.mean_delta)}"
                for metric in policy_result.paired_metrics
            )

    return "\n".join(lines)


def _load_json_object(path: Path, artifact_name: str) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise RunArtifactError(f"Could not read {artifact_name} {path}: {error}") from error
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise RunArtifactError(
            f"Invalid JSON in {path} at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from error
    if not isinstance(value, dict):
        raise RunArtifactError(f"Malformed {artifact_name} {path}: top level must be a JSON object")
    return value


def _load_csv(path: Path, expected_fieldnames: tuple[str, ...]) -> tuple[bytes, list[dict[str, str]]]:
    try:
        contents = path.read_bytes()
        text = contents.decode("utf-8")
    except UnicodeDecodeError as error:
        raise RunArtifactError(f"Invalid UTF-8 CSV in {path}: {error}") from error
    except OSError as error:
        raise RunArtifactError(f"Could not read CSV {path}: {error}") from error

    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if reader.fieldnames != list(expected_fieldnames):
            actual = ", ".join(reader.fieldnames or ()) or "<missing header>"
            raise RunArtifactError(
                f"Invalid CSV header in {path}: expected "
                f"{', '.join(expected_fieldnames)}, found {actual}"
            )
        rows = list(reader)
    except csv.Error as error:
        raise RunArtifactError(f"Invalid CSV structure in {path}: {error}") from error

    validated_rows: list[dict[str, str]] = []
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise RunArtifactError(f"Invalid CSV structure in {path} at row {row_number}")
        validated_rows.append({key: value for key, value in row.items() if key is not None})
    return contents, validated_rows


def _validate_metadata(
    metadata: dict[str, Any], config: ExperimentRunConfig, path: Path
) -> None:
    required = {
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
    missing = sorted(required - set(metadata))
    if missing:
        raise RunArtifactError(
            f"Malformed metadata {path}: missing required field(s): {', '.join(missing)}"
        )
    if not isinstance(metadata["run_id"], str) or not metadata["run_id"]:
        raise RunArtifactError(f"Malformed metadata {path}: 'run_id' must be a nonempty string")
    if metadata["experiment"] != config.experiment:
        raise RunArtifactError(
            f"Malformed metadata {path}: experiment does not match config snapshot"
        )
    policies = metadata["policies"]
    if not isinstance(policies, list) or any(
        not isinstance(policy, str) for policy in policies
    ):
        raise RunArtifactError(
            f"Malformed metadata {path}: 'policies' must be a list of strings"
        )
    if tuple(policies) != config.policies:
        raise RunArtifactError(
            f"Malformed metadata {path}: policies do not match config snapshot"
        )
    seeds = metadata["seeds"]
    if not isinstance(seeds, list) or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        raise RunArtifactError(
            f"Malformed metadata {path}: 'seeds' must be a list of integers"
        )
    if tuple(seeds) != config.seeds:
        raise RunArtifactError(f"Malformed metadata {path}: seeds do not match config snapshot")
    if (
        isinstance(metadata["worker_count"], bool)
        or not isinstance(metadata["worker_count"], int)
        or metadata["worker_count"] < 1
    ):
        raise RunArtifactError(
            f"Malformed metadata {path}: 'worker_count' must be a positive integer"
        )
    expected_trial_count = len(config.policies) * len(config.seeds)
    if metadata["trial_count"] != expected_trial_count:
        raise RunArtifactError(
            f"Malformed metadata {path}: 'trial_count' must equal {expected_trial_count}"
        )
    _validate_timestamp(metadata["started_at_utc"], "started_at_utc", path)
    _validate_timestamp(metadata["completed_at_utc"], "completed_at_utc", path)
    _validate_finite_number(metadata["elapsed_seconds"], "elapsed_seconds", path)
    if metadata["elapsed_seconds"] < 0:
        raise RunArtifactError(
            f"Malformed metadata {path}: 'elapsed_seconds' must be nonnegative"
        )
    for field_name in ("python_version", "platform"):
        if not isinstance(metadata[field_name], str) or not metadata[field_name]:
            raise RunArtifactError(
                f"Malformed metadata {path}: '{field_name}' must be a nonempty string"
            )
    if metadata["git_commit"] is not None and (
        not isinstance(metadata["git_commit"], str) or not metadata["git_commit"]
    ):
        raise RunArtifactError(
            f"Malformed metadata {path}: 'git_commit' must be a string or null"
        )
    if metadata["git_dirty"] is not None and not isinstance(metadata["git_dirty"], bool):
        raise RunArtifactError(
            f"Malformed metadata {path}: 'git_dirty' must be a boolean or null"
        )


def _validate_timestamp(value: Any, field_name: str, path: Path) -> None:
    if not isinstance(value, str):
        raise RunArtifactError(f"Malformed metadata {path}: '{field_name}' must be a timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise RunArtifactError(
            f"Malformed metadata {path}: '{field_name}' is not an ISO timestamp"
        ) from error
    if timestamp.tzinfo is None:
        raise RunArtifactError(
            f"Malformed metadata {path}: '{field_name}' must include a timezone"
        )


def _validate_trial_rows(
    rows: list[dict[str, str]], config: ExperimentRunConfig, path: Path
) -> None:
    module = _EXPERIMENT_MODULES[config.experiment]
    if not rows:
        raise RunArtifactError(f"Malformed trial metrics {path}: no trial rows")
    expected_policies = _display_policies(config)
    expected_pairs = {
        (policy, seed) for policy in expected_policies for seed in config.seeds
    }
    expected_trial_numbers = {
        (policy, seed): seed_order
        for policy in expected_policies
        for seed_order, seed in enumerate(config.seeds)
    }
    actual_pairs: set[tuple[str, int]] = set()
    for row_number, row in enumerate(rows, start=2):
        policy = row["policy"]
        seed = _parse_integer(row["seed"], "seed", path, row_number)
        trial = _parse_integer(row["trial"], "trial", path, row_number)
        for column in module.NUMERIC_TRIAL_FIELDS:
            _parse_csv_number(row[column], column, path, row_number)
        pair = (policy, seed)
        if pair in actual_pairs:
            raise RunArtifactError(
                f"Malformed trial metrics {path}: duplicate policy/seed pair "
                f"{policy!r}/{seed}"
            )
        if pair in expected_trial_numbers and trial != expected_trial_numbers[pair]:
            raise RunArtifactError(
                f"Malformed trial metrics {path}: trial number for "
                f"{policy!r}/{seed} does not match config seed order"
            )
        actual_pairs.add(pair)
    if actual_pairs != expected_pairs:
        raise RunArtifactError(
            f"Malformed trial metrics {path}: policy/seed rows do not match config snapshot"
        )


def _validate_summary_rows(
    rows: list[dict[str, str]], config: ExperimentRunConfig, path: Path
) -> None:
    module = _EXPERIMENT_MODULES[config.experiment]
    if not rows:
        raise RunArtifactError(f"Malformed summary metrics {path}: no summary rows")
    expected_policies = set(_display_policies(config))
    actual_policies: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        policy = row["policy"]
        if policy in actual_policies:
            raise RunArtifactError(
                f"Malformed summary metrics {path}: duplicate policy row {policy!r}"
            )
        actual_policies.add(policy)
        for column in module.SUMMARY_FIELDNAMES[1:]:
            _parse_csv_number(row[column], column, path, row_number)
    if actual_policies != expected_policies:
        raise RunArtifactError(
            f"Malformed summary metrics {path}: policy rows do not match config snapshot"
        )


def _validate_finite_number(value: Any, field_name: str, path: Path) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RunArtifactError(
            f"Malformed metadata {path}: '{field_name}' must be a finite number"
        )


def _parse_integer(value: str, column: str, path: Path, row_number: int) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise RunArtifactError(
            f"Invalid integer '{column}' in {path} at row {row_number}: {value!r}"
        ) from error
    if str(parsed) != value:
        raise RunArtifactError(
            f"Invalid integer '{column}' in {path} at row {row_number}: {value!r}"
        )
    return parsed


def _parse_csv_number(value: str, column: str, path: Path, row_number: int) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise RunArtifactError(
            f"Invalid numeric '{column}' in {path} at row {row_number}: {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise RunArtifactError(
            f"Invalid numeric '{column}' in {path} at row {row_number}: {value!r}"
        )
    return parsed


def _compare_policy(
    policy: str,
    experiment: str,
    summary_a: Mapping[str, str],
    summary_b: Mapping[str, str],
    trials_a: Mapping[tuple[str, int], Mapping[str, str]],
    trials_b: Mapping[tuple[str, int], Mapping[str, str]],
    seeds_a: tuple[int, ...],
    seeds_b: tuple[int, ...],
) -> PolicyComparison:
    metrics = tuple(
        _compare_metric(column, label, summary_a, summary_b)
        for column, label in _SUMMARY_METRICS[experiment]
        if column in summary_a and column in summary_b
    )
    seed_set_b = set(seeds_b)
    seed_set_a = set(seeds_a)
    shared_seeds = tuple(seed for seed in seeds_a if seed in seed_set_b)
    seeds_only_a = tuple(seed for seed in seeds_a if seed not in seed_set_b)
    seeds_only_b = tuple(seed for seed in seeds_b if seed not in seed_set_a)

    paired_metrics: tuple[PairedMetricDelta, ...] = ()
    if shared_seeds:
        paired_metrics = tuple(
            PairedMetricDelta(
                column=column,
                label=label,
                mean_delta=sum(
                    float(trials_b[(policy, seed)][column])
                    - float(trials_a[(policy, seed)][column])
                    for seed in shared_seeds
                )
                / len(shared_seeds),
            )
            for column, label in _PAIRED_METRICS[experiment]
            if all(
                column in trials_a[(policy, seed)]
                and column in trials_b[(policy, seed)]
                for seed in shared_seeds
            )
        )
    return PolicyComparison(
        policy=policy,
        metrics=metrics,
        shared_seeds=shared_seeds,
        seeds_only_a=seeds_only_a,
        seeds_only_b=seeds_only_b,
        paired_metrics=paired_metrics,
    )


def _compare_metric(
    column: str, label: str, summary_a: Mapping[str, str], summary_b: Mapping[str, str]
) -> MetricComparison:
    value_a = float(summary_a[column])
    value_b = float(summary_b[column])
    delta = value_b - value_a
    is_rate = "failure_rate" in column
    return MetricComparison(
        column=column,
        label=label,
        value_a=value_a,
        value_b=value_b,
        absolute_delta=delta,
        relative_change_pct=(delta / value_a * 100 if value_a != 0 else None),
        percentage_point_delta=(delta * 100 if is_rate else None),
        direction=_metric_direction(column),
    )


def _comparison_warnings(run_a: LoadedRun, run_b: LoadedRun) -> tuple[str, ...]:
    warnings: list[str] = []
    commit_a = run_a.metadata["git_commit"]
    commit_b = run_b.metadata["git_commit"]
    if commit_a != commit_b:
        warnings.append(
            "Git commits differ "
            f"(A: {_format_commit(commit_a)}, B: {_format_commit(commit_b)})."
        )
    dirty_a = run_a.metadata["git_dirty"]
    dirty_b = run_b.metadata["git_dirty"]
    if dirty_a is True or dirty_b is True:
        warnings.append("One or both runs were produced from a dirty working tree.")
    elif dirty_a != dirty_b:
        warnings.append("Git dirty-state values differ.")
    if run_a.metadata["python_version"] != run_b.metadata["python_version"]:
        warnings.append("Python versions differ.")
    if set(run_a.config.policies) != set(run_b.config.policies):
        warnings.append("Policy sets differ; only common policies are compared.")
    if set(run_a.config.seeds) != set(run_b.config.seeds):
        warnings.append(
            "Seed sets differ; summary metrics were computed from different trial sets."
        )
    return tuple(warnings)


def _display_policies(config: ExperimentRunConfig) -> tuple[str, ...]:
    return tuple(policy_display_name(policy) for policy in config.policies)


def _rows_by_policy(rows: tuple[Mapping[str, str], ...]) -> dict[str, Mapping[str, str]]:
    return {row["policy"]: row for row in rows}


def _trial_rows_by_policy_and_seed(
    rows: tuple[Mapping[str, str], ...],
) -> dict[tuple[str, int], Mapping[str, str]]:
    return {(row["policy"], int(row["seed"])): row for row in rows}


def _metric_direction(column: str) -> str | None:
    if any(
        token in column
        for token in ("latency", "queue_delay", "failure_rate", "cost", "service_time")
    ):
        return "lower"
    return None


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _format_commit(commit: Any) -> str:
    if commit is None:
        return "unavailable"
    return str(commit)[:12]


def _metric_table_header() -> str:
    return f"{'Metric':<28} {'Run A':>11} {'Run B':>11} {'Delta':>12} {'Change':>22}"


def _format_metric(metric: MetricComparison) -> str:
    value_a = _format_percentage(metric.value_a) if metric.percentage_point_delta is not None else _format_number(metric.value_a)
    value_b = _format_percentage(metric.value_b) if metric.percentage_point_delta is not None else _format_number(metric.value_b)
    delta = (
        f"{metric.percentage_point_delta:+.2f} pp"
        if metric.percentage_point_delta is not None
        else _format_number(metric.absolute_delta, signed=True)
    )
    if metric.relative_change_pct is None:
        change = "n/a (Run A is 0)"
    else:
        change = f"{metric.relative_change_pct:+.2f}%"
        assessment = _direction_assessment(metric)
        if assessment:
            change = f"{change} ({assessment})"
    return f"{metric.label:<28} {value_a:>11} {value_b:>11} {delta:>12} {change:>22}"


def _direction_assessment(metric: MetricComparison) -> str | None:
    if metric.direction is None:
        return None
    if metric.absolute_delta == 0:
        return "unchanged"
    if metric.direction == "lower":
        return "better" if metric.absolute_delta < 0 else "worse"
    return "better" if metric.absolute_delta > 0 else "worse"


def _format_number(value: float, *, signed: bool = False) -> str:
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _format_percentage(value: float) -> str:
    return f"{value:.2%}"


def _format_seed_list(seeds: tuple[int, ...]) -> str:
    return "[" + ", ".join(str(seed) for seed in seeds) + "]" if seeds else "none"
