"""JSON configuration parsing for canonical experiment runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .policy_registry import (
    POLICY_REGISTRY,
    is_policy_supported_by_experiment,
)

SUPPORTED_EXPERIMENTS = ("baseline", "regime_change", "heterogeneous")
_REQUIRED_FIELDS = frozenset({"experiment", "policies", "seeds", "output_dir"})


class ConfigurationError(ValueError):
    """Raised when a run configuration cannot be parsed or validated."""


@dataclass(frozen=True)
class ExperimentRunConfig:
    """Validated choices for one canonical run.

    ``output_dir`` retains its JSON field name for schema compatibility, but
    names the parent directory where this execution publishes one run folder.
    """

    experiment: str
    policies: tuple[str, ...]
    seeds: tuple[int, ...]
    output_dir: Path


def load_experiment_config(path: Path) -> ExperimentRunConfig:
    """Read, validate, and return an immutable experiment run configuration."""
    config_path = Path(path)
    try:
        contents = config_path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigurationError(f"Configuration file not found: {config_path}") from error
    except OSError as error:
        raise ConfigurationError(
            f"Could not read configuration file {config_path}: {error.strerror or error}"
        ) from error

    try:
        raw_config = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"Invalid JSON in {config_path} at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from error

    if not isinstance(raw_config, dict):
        raise ConfigurationError("Configuration top level must be a JSON object.")

    _validate_fields(raw_config)
    experiment = _validate_experiment(raw_config["experiment"])
    policies = _validate_policies(raw_config["policies"], experiment)
    seeds = _validate_seeds(raw_config["seeds"])
    output_dir = _validate_output_dir(raw_config["output_dir"])
    return ExperimentRunConfig(
        experiment=experiment,
        policies=policies,
        seeds=seeds,
        output_dir=output_dir,
    )


def _validate_fields(raw_config: dict[str, Any]) -> None:
    unexpected_fields = sorted(set(raw_config) - _REQUIRED_FIELDS)
    if unexpected_fields:
        raise ConfigurationError(
            "Unexpected configuration field(s): " + ", ".join(unexpected_fields)
        )

    missing_fields = sorted(_REQUIRED_FIELDS - set(raw_config))
    if missing_fields:
        raise ConfigurationError(
            "Missing required configuration field(s): " + ", ".join(missing_fields)
        )


def _validate_experiment(value: Any) -> str:
    if not isinstance(value, str):
        raise ConfigurationError("Configuration field 'experiment' must be a string.")
    if value not in SUPPORTED_EXPERIMENTS:
        raise ConfigurationError(
            f"Unknown experiment {value!r}; expected one of: "
            + ", ".join(SUPPORTED_EXPERIMENTS)
        )
    return value


def _validate_policies(value: Any, experiment: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError(
            "Configuration field 'policies' must be a nonempty list of strings."
        )
    if any(not isinstance(policy, str) or not policy for policy in value):
        raise ConfigurationError(
            "Configuration field 'policies' must be a nonempty list of strings."
        )

    policies = tuple(value)
    if len(set(policies)) != len(policies):
        raise ConfigurationError("Configuration field 'policies' must not contain duplicates.")

    for policy in policies:
        if policy not in POLICY_REGISTRY:
            raise ConfigurationError(
                f"Unknown policy {policy!r}; expected one of: "
                + ", ".join(POLICY_REGISTRY)
            )
        if not is_policy_supported_by_experiment(policy, experiment):
            raise ConfigurationError(
                f"Policy {policy!r} is not supported by experiment {experiment!r}."
            )
    return policies


def _validate_seeds(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError(
            "Configuration field 'seeds' must be a nonempty list of nonnegative integers."
        )
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in value):
        raise ConfigurationError(
            "Configuration field 'seeds' must be a nonempty list of nonnegative integers."
        )

    seeds = tuple(value)
    if len(set(seeds)) != len(seeds):
        raise ConfigurationError("Configuration field 'seeds' must not contain duplicates.")
    return seeds


def _validate_output_dir(value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(
            "Configuration field 'output_dir' must be a nonempty path string."
        )
    return Path(value)
