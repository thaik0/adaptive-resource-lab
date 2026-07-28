from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from adaptive_resource_lab.config import (
    ConfigurationError,
    ExperimentRunConfig,
    load_experiment_config,
)


def write_config(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def valid_payload() -> dict[str, object]:
    return {
        "experiment": "heterogeneous",
        "policies": ["least_loaded", "contextual_queue_aware_ucb"],
        "seeds": [0, 3],
        "output_dir": "results/config_runs/example",
    }


def test_valid_configuration_loads_as_an_immutable_model(tmp_path: Path) -> None:
    config = load_experiment_config(write_config(tmp_path, valid_payload()))

    assert config == ExperimentRunConfig(
        experiment="heterogeneous",
        policies=("least_loaded", "contextual_queue_aware_ucb"),
        seeds=(0, 3),
        output_dir=Path("results/config_runs/example"),
    )
    with pytest.raises(FrozenInstanceError):
        config.experiment = "baseline"  # type: ignore[misc]


def test_missing_configuration_file_is_clear(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_experiment_config(tmp_path / "missing.json")


def test_invalid_json_is_clear(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Invalid JSON"):
        load_experiment_config(path)


def test_non_object_top_level_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="top level must be a JSON object"):
        load_experiment_config(write_config(tmp_path, ["not", "an", "object"]))


def test_missing_required_field_is_rejected(tmp_path: Path) -> None:
    payload = valid_payload()
    del payload["seeds"]

    with pytest.raises(ConfigurationError, match="Missing required.*seeds"):
        load_experiment_config(write_config(tmp_path, payload))


def test_unexpected_field_is_rejected(tmp_path: Path) -> None:
    payload = valid_payload()
    payload["seed"] = [0]

    with pytest.raises(ConfigurationError, match="Unexpected.*seed"):
        load_experiment_config(write_config(tmp_path, payload))


def test_experiment_must_be_a_known_string(tmp_path: Path) -> None:
    payload = valid_payload()
    payload["experiment"] = "other"

    with pytest.raises(ConfigurationError, match="Unknown experiment.*baseline"):
        load_experiment_config(write_config(tmp_path, payload))

    payload["experiment"] = 3
    with pytest.raises(ConfigurationError, match="experiment.*string"):
        load_experiment_config(write_config(tmp_path, payload))


def test_empty_or_duplicate_policies_are_rejected(tmp_path: Path) -> None:
    payload = valid_payload()
    payload["policies"] = []

    with pytest.raises(ConfigurationError, match="policies.*nonempty"):
        load_experiment_config(write_config(tmp_path, payload))

    payload["policies"] = ["least_loaded", "least_loaded"]
    with pytest.raises(ConfigurationError, match="policies.*duplicates"):
        load_experiment_config(write_config(tmp_path, payload))


def test_unknown_and_incompatible_policies_are_rejected(tmp_path: Path) -> None:
    payload = valid_payload()
    payload["policies"] = ["not_a_policy"]

    with pytest.raises(ConfigurationError, match="Unknown policy.*random"):
        load_experiment_config(write_config(tmp_path, payload))

    payload["experiment"] = "baseline"
    payload["policies"] = ["contextual_queue_aware_ucb"]
    with pytest.raises(ConfigurationError, match="not supported by experiment 'baseline'"):
        load_experiment_config(write_config(tmp_path, payload))


@pytest.mark.parametrize("seeds, message", [
    ([], "nonempty"),
    ([-1], "nonnegative"),
    ([True], "nonnegative"),
    ([0, 0], "duplicates"),
])
def test_invalid_seeds_are_rejected(
    tmp_path: Path, seeds: list[int] | list[bool], message: str
) -> None:
    payload = valid_payload()
    payload["seeds"] = seeds

    with pytest.raises(ConfigurationError, match=f"seeds.*{message}"):
        load_experiment_config(write_config(tmp_path, payload))


def test_invalid_output_directory_type_is_rejected(tmp_path: Path) -> None:
    payload = valid_payload()
    payload["output_dir"] = 7

    with pytest.raises(ConfigurationError, match="output_dir.*path string"):
        load_experiment_config(write_config(tmp_path, payload))
