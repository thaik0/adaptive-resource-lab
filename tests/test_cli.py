from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adaptive_resource_lab import cli
from adaptive_resource_lab.runner import TrialExecutionError, TrialTask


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

    def fake_runner(config: object, workers: int = 1) -> SimpleNamespace:
        captured_configs.append(config)
        assert workers == 1
        return SimpleNamespace(
            trial_count=1,
            elapsed_seconds=0.25,
            run_dir=tmp_path / "output" / "example-run",
        )

    monkeypatch.setattr(cli, "run_configured_experiment", fake_runner)

    assert cli.main(["run", str(config_path)]) == 0
    assert len(captured_configs) == 1
    output = capsys.readouterr().out
    assert "Completed 1 trials with 1 worker(s)" in output
    assert "Run:" in output


def test_workers_argument_is_forwarded_to_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_valid_config(tmp_path)
    captured_workers: list[int] = []

    def fake_runner(config: object, workers: int = 1) -> SimpleNamespace:
        captured_workers.append(workers)
        return SimpleNamespace(
            trial_count=1,
            elapsed_seconds=0.25,
            run_dir=tmp_path / "output" / "example-run",
        )

    monkeypatch.setattr(cli, "run_configured_experiment", fake_runner)

    assert cli.main(["run", str(config_path), "--workers", "2"]) == 0
    assert captured_workers == [2]


@pytest.mark.parametrize("preset", ("quick", "stress"))
def test_benchmark_command_forwards_the_selected_preset(
    monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    captured_presets: list[str] = []

    def fake_benchmark(preset: str) -> tuple[object, ...]:
        captured_presets.append(preset)
        return ()

    monkeypatch.setattr(cli, "run_benchmark", fake_benchmark)

    assert cli.main(["benchmark", "--preset", preset]) == 0
    assert captured_presets == [preset]


def test_profile_command_forwards_the_focused_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_arguments: list[tuple[int, int, int]] = []

    def fake_profile(
        *, request_count: int, trial_count: int, server_count: int
    ) -> object:
        captured_arguments.append((request_count, trial_count, server_count))
        return object()

    monkeypatch.setattr(cli, "run_profile", fake_profile)

    assert cli.main(
        ["profile", "--requests", "12", "--trials", "2", "--servers", "10"]
    ) == 0
    assert cli.main(["profile"]) == 0
    assert captured_arguments == [(12, 2, 10), (60_000, 20, 3)]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["profile", "--requests", "0"], "at least 1"),
        (["profile", "--requests", "13"], "divisible by three"),
        (["profile", "--trials", "0"], "at least 1"),
        (["profile", "--servers", "0"], "at least 1"),
    ],
)
def test_invalid_profile_inputs_exit_with_a_readable_parser_error(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)

    assert error.value.code != 0
    assert message in capsys.readouterr().err


def test_unknown_benchmark_preset_exits_with_a_readable_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["benchmark", "--preset", "not-a-preset"])

    assert error.value.code != 0
    assert "Unknown benchmark preset" in capsys.readouterr().err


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


@pytest.mark.parametrize("value", ["0", "-1", "two", "true"])
def test_invalid_workers_exit_with_a_readable_parser_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["run", str(write_valid_config(tmp_path)), "--workers", value])

    assert error.value.code != 0
    assert "workers must be" in capsys.readouterr().err


def test_trial_failure_exits_nonzero_with_trial_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_runner(config: object, workers: int = 1) -> SimpleNamespace:
        raise TrialExecutionError(
            TrialTask("baseline", "least_loaded", 7, 0, 0),
            RuntimeError("controlled failure"),
        )

    monkeypatch.setattr(cli, "run_configured_experiment", failing_runner)

    with pytest.raises(SystemExit) as error:
        cli.main(["run", str(write_valid_config(tmp_path))])

    assert error.value.code != 0
    stderr = capsys.readouterr().err
    assert "experiment: baseline" in stderr
    assert "policy: least_loaded" in stderr
    assert "seed: 7" in stderr
