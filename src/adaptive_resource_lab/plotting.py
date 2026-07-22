"""Matplotlib plots for already-aggregated baseline experiment data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import matplotlib

# The experiment only saves files, so it should never require an interactive GUI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class _MetricAggregateLike(Protocol):
    """Structural type for a trial-level metric aggregate."""

    mean: float
    std: float


class _PolicySummaryLike(Protocol):
    """Structural type shared by stationary and phase experiment summaries."""

    policy: str
    metrics: Mapping[str, _MetricAggregateLike]


def plot_metric_bar_chart(
    summaries: Sequence[_PolicySummaryLike],
    *,
    metric_name: str,
    output_path: Path,
    title: str,
    y_label: str,
) -> None:
    """Save a mean-and-standard-deviation bar chart for one trial metric."""
    labels = [summary.policy for summary in summaries]
    means = [summary.metrics[metric_name].mean for summary in summaries]
    standard_deviations = [summary.metrics[metric_name].std for summary in summaries]

    figure, axis = plt.subplots()
    axis.bar(labels, means, yerr=standard_deviations, capsize=4)
    axis.set_xlabel("Routing policy")
    axis.set_ylabel(y_label)
    axis.set_title(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)


def plot_server_usage(
    summaries: Sequence[_PolicySummaryLike], output_path: Path
) -> None:
    """Save a grouped bar chart of mean request counts by server and policy."""
    policy_indexes = list(range(len(summaries)))
    width = 0.24
    figure, axis = plt.subplots()
    for offset_index, server_id in enumerate((0, 1, 2)):
        positions = [
            index + (offset_index - 1) * width for index in policy_indexes
        ]
        values = [
            summary.metrics[f"server_{server_id}_requests"].mean
            for summary in summaries
        ]
        axis.bar(positions, values, width=width, label=f"Server {server_id}")

    axis.set_xlabel("Routing policy")
    axis.set_ylabel("Mean requests routed")
    axis.set_title("Mean Server Usage Across Trials")
    axis.set_xticks(policy_indexes, [summary.policy for summary in summaries])
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)


def create_baseline_plots(
    summaries: Sequence[_PolicySummaryLike], output_dir: Path
) -> None:
    """Create all five required baseline plots from aggregate experiment data."""
    output_dir = Path(output_dir)
    plot_metric_bar_chart(
        summaries,
        metric_name="mean_total_latency",
        output_path=output_dir / "mean_latency.png",
        title="Mean Total Latency Across Trials",
        y_label="Mean total latency",
    )
    plot_metric_bar_chart(
        summaries,
        metric_name="p95_total_latency",
        output_path=output_dir / "p95_latency.png",
        title="p95 Total Latency Across Trials",
        y_label="Mean trial-level p95 total latency",
    )
    plot_metric_bar_chart(
        summaries,
        metric_name="mean_queue_delay",
        output_path=output_dir / "mean_queue_delay.png",
        title="Mean Queue Delay Across Trials",
        y_label="Mean queue delay",
    )
    plot_metric_bar_chart(
        summaries,
        metric_name="mean_cost_per_request",
        output_path=output_dir / "mean_cost.png",
        title="Mean Cost Per Request Across Trials",
        y_label="Mean cost per request",
    )
    plot_server_usage(summaries, output_dir / "server_usage.png")


def plot_server_usage_by_phase(
    summaries: Sequence[_PolicySummaryLike], output_path: Path
) -> None:
    """Save paired grouped bars for pre- and post-change server usage."""
    policy_indexes = list(range(len(summaries)))
    width = 0.24
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for phase, axis, title in (
        ("pre", axes[0], "Mean Server Usage Before Change"),
        ("post", axes[1], "Mean Server Usage After Change"),
    ):
        for offset_index, server_id in enumerate((0, 1, 2)):
            positions = [
                index + (offset_index - 1) * width for index in policy_indexes
            ]
            values = [
                summary.metrics[f"{phase}_server_{server_id}_requests"].mean
                for summary in summaries
            ]
            axis.bar(positions, values, width=width, label=f"Server {server_id}")

        axis.set_xlabel("Routing policy")
        axis.set_title(title)
        axis.set_xticks(policy_indexes, [summary.policy for summary in summaries])
        axis.tick_params(axis="x", labelrotation=20)

    axes[0].set_ylabel("Mean requests routed")
    axes[1].legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)


def create_regime_change_plots(
    summaries: Sequence[_PolicySummaryLike], output_dir: Path
) -> None:
    """Create the four required plots for the nonstationary experiment."""
    output_dir = Path(output_dir)
    plot_metric_bar_chart(
        summaries,
        metric_name="overall_mean_latency",
        output_path=output_dir / "overall_mean_latency.png",
        title="Overall Mean Latency Across Trials",
        y_label="Mean total latency",
    )
    plot_metric_bar_chart(
        summaries,
        metric_name="post_change_mean_latency",
        output_path=output_dir / "post_change_mean_latency.png",
        title="Post-Change Mean Latency Across Trials",
        y_label="Mean post-change total latency",
    )
    plot_metric_bar_chart(
        summaries,
        metric_name="post_change_mean_queue_delay",
        output_path=output_dir / "post_change_queue_delay.png",
        title="Post-Change Mean Queue Delay Across Trials",
        y_label="Mean post-change queue delay",
    )
    plot_server_usage_by_phase(summaries, output_dir / "server_usage_by_phase.png")
