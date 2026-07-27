from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adaptive_resource_lab import cli


def write_valid_config(tmp_path: Path) -> Path:
    path = tmp_path / "run.json"
    path.write_text(
        json.dumps(
            {
                "experiment": "baseline",
                "policies": ["least_loaded"],
                "seeds": [0],
                "output_dir": str(tmp_path / "output"),
            }
        ),
        encoding="utf-8",
    )
    return path


def test_run_command_loads_a_valid_config_and_prints_a_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = write_valid_config(tmp_path)
    captured_configs = []

    def fake_runner(config: object) -> SimpleNamespace:
        captured_configs.append(config)
        return SimpleNamespace(trials=(object(),), summaries=(object(),))

    monkeypatch.setattr(cli, "run_configured_experiment", fake_runner)

    assert cli.main(["run", str(config_path)]) == 0
    assert len(captured_configs) == 1
    assert "Completed baseline: 1 trial(s), 1 policy/policies" in capsys.readouterr().out


def test_invalid_config_returns_a_readable_nonzero_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["run", str(tmp_path / "missing.json")])

    assert error.value.code != 0
    assert "Configuration file not found" in capsys.readouterr().err


def test_help_and_missing_config_argument_exit_cleanly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as help_error:
        cli.main(["--help"])
    assert help_error.value.code == 0
    assert "Run a canonical Adaptive Resource Lab experiment" in capsys.readouterr().out

    with pytest.raises(SystemExit) as argument_error:
        cli.main(["run"])
    assert argument_error.value.code != 0
    assert "the following arguments are required: config" in capsys.readouterr().err
