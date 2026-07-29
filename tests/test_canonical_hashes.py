"""End-to-end locks for the six canonical scientific CSV artifacts."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import ModuleType

from adaptive_resource_lab import baseline, heterogeneous, regime_change


EXPECTED_CANONICAL_HASHES = {
    "baseline/trial_metrics.csv": (
        "139b6a22f01b51ccf40b6b8f3657b58f7003ac125f5cf2e874e52474cf89c30f"
    ),
    "baseline/summary_metrics.csv": (
        "afb3242f04be88c3a0a292aec573aab0dbae40afed6e250b3dec236076036c3a"
    ),
    "regime_change/trial_metrics.csv": (
        "3f748f442f14dfec2acf4c43e84d803dc634ac651eb23be1d178bd3490fb13c5"
    ),
    "regime_change/summary_metrics.csv": (
        "de2c0facb7a1ec7880ec919cf3e46676595e0e06f49ef712373438e6e429da96"
    ),
    "heterogeneous/trial_metrics.csv": (
        "0639e04404c98994a3aac6ca8f8639ea0bce2f0e80d0d14f814271c951a443e9"
    ),
    "heterogeneous/summary_metrics.csv": (
        "04587963d96c5e5652aa63f1f985fd4f909ee8eb128adc82073b5434d90948d4"
    ),
}


def _write_canonical_csvs(module: ModuleType, output_dir: Path) -> None:
    trials = module.run_trials()
    summaries = module.aggregate_trial_results(trials)
    module.write_trial_metrics_csv(trials, output_dir / "trial_metrics.csv")
    module.write_summary_metrics_csv(summaries, output_dir / "summary_metrics.csv")


def test_canonical_scientific_csv_hashes_are_unchanged(tmp_path: Path) -> None:
    for experiment, module in (
        ("baseline", baseline),
        ("regime_change", regime_change),
        ("heterogeneous", heterogeneous),
    ):
        output_dir = tmp_path / experiment
        _write_canonical_csvs(module, output_dir)

        for filename in ("trial_metrics.csv", "summary_metrics.csv"):
            artifact = output_dir / filename
            expected_hash = EXPECTED_CANONICAL_HASHES[f"{experiment}/{filename}"]
            assert sha256(artifact.read_bytes()).hexdigest() == expected_hash
