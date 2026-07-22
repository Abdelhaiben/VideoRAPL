"""Matplotlib figure generation for embedded PyQt5 session results."""

from __future__ import annotations

import math
from collections import OrderedDict

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.transforms import blended_transform_factory

from config import CONFIDENCE_THRESHOLD, LABEL_COLORS
from utils import format_duration

TEXT_COLOR = "#E5E7EB"
MUTED_COLOR = "#94A3B8"
GRID_COLOR = "#334155"
PLOT_BACKGROUND = "#0F172A"
FIGURE_BACKGROUND = "#101B2D"
PRIMARY_LINE = "#F8FAFC"
SECONDARY_LINE = "#22D3EE"
THRESHOLD_COLOR = "#F97316"


class Visualizer:
    """Create publication-ready matplotlib figures for application embedding."""

    def create_power_graph(self, raw_df: pd.DataFrame, segments: list[dict]) -> Figure:
        """Create the main power graph with timeline overlays."""

        figure = Figure(figsize=(11.0, 5.8))
        figure.patch.set_facecolor(FIGURE_BACKGROUND)
        figure.patch.set_alpha(1.0)
        figure.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.14)
        axis = figure.add_subplot(111)
        axis.set_title("Power Consumption Timeline", pad=18)
        axis.set_xlabel("Elapsed Time (MM:SS)")
        axis.set_ylabel("Power (W)")
        axis.set_facecolor(PLOT_BACKGROUND)
        self._style_axis(axis)

        if raw_df.empty:
            axis.text(0.5, 0.5, "No power data available", ha="center", va="center", transform=axis.transAxes)
            return figure

        elapsed_s = raw_df["elapsed_s"].to_numpy()
        pkg_power = raw_df["power_pkg_W"].to_numpy()
        core_power = raw_df["power_core_W"].to_numpy()
        total_duration = float(max(raw_df["elapsed_s"].max(), segments[-1]["end_time"] if segments else 0.0))

        for segment in segments:
            axis.axvspan(
                segment["start_time"],
                segment["end_time"],
                color=segment["color"],
                alpha=0.18,
                linewidth=0,
            )

        axis.plot(elapsed_s, pkg_power, color=PRIMARY_LINE, linewidth=2.6, label="Package Power")
        axis.plot(
            elapsed_s,
            core_power,
            color=SECONDARY_LINE,
            linewidth=1.9,
            linestyle="--",
            label="Core Power",
        )

        label_transform = blended_transform_factory(axis.transData, axis.transAxes)
        for index, segment in enumerate(segments):
            if index > 0:
                axis.axvline(
                    segment["start_time"],
                    color=MUTED_COLOR,
                    linewidth=0.9,
                    linestyle="--",
                    alpha=0.42,
                )

            if segment["duration_s"] < max(total_duration * 0.06, 8.0):
                continue

            midpoint = segment["start_time"] + (segment["duration_s"] / 2.0)
            axis.text(
                midpoint,
                0.96,
                segment["display_label"],
                transform=label_transform,
                ha="center",
                va="top",
                fontsize=8,
                color=TEXT_COLOR,
                clip_on=True,
            )

        axis.grid(axis="y", linestyle="-", linewidth=0.8, alpha=0.32)
        axis.tick_params(axis="both", labelsize=9)
        self._apply_time_axis(axis, total_duration)
        self._style_legend(axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2))
        return figure

    def create_timeline_bar(self, segments: list[dict], total_duration: float) -> Figure:
        """Create a single horizontal stacked timeline bar."""

        figure = Figure(figsize=(11.0, 2.8))
        figure.patch.set_facecolor(FIGURE_BACKGROUND)
        figure.patch.set_alpha(1.0)
        figure.subplots_adjust(left=0.05, right=0.98, top=0.78, bottom=0.28)
        axis = figure.add_subplot(111)
        axis.set_title("Detected Workload Timeline", pad=12)
        axis.set_xlim(0, max(total_duration, 1.0))
        axis.set_ylim(-0.68, 0.68)
        axis.set_facecolor(PLOT_BACKGROUND)
        axis.set_yticks([])
        self._style_axis(axis, hide_left=True)
        axis.grid(False)

        if not segments:
            axis.text(0.5, 0.5, "No segments available", ha="center", va="center", transform=axis.transAxes)
            return figure

        for segment in segments:
            bar_height = 0.42
            axis.add_patch(
                FancyBboxPatch(
                    (segment["start_time"], -bar_height / 2.0),
                    segment["duration_s"],
                    bar_height,
                    boxstyle="round,pad=0.012,rounding_size=0.08",
                    linewidth=1.2,
                    edgecolor="#D7ECFF",
                    facecolor=segment["color"],
                    alpha=0.95,
                )
            )

            if segment["duration_s"] >= max(total_duration * 0.10, 12.0):
                axis.text(
                    segment["start_time"] + (segment["duration_s"] / 2.0),
                    0,
                    segment["display_label"],
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    weight="bold",
                )

        self._apply_time_axis(axis, total_duration)

        legend_items = OrderedDict()
        for segment in segments:
            legend_items.setdefault(
                segment["display_label"],
                Patch(facecolor=segment["color"], edgecolor="none", label=segment["display_label"]),
            )

        self._style_legend(figure.legend(
            list(legend_items.values()),
            list(legend_items.keys()),
            loc="lower center",
            ncol=min(5, len(legend_items)),
            bbox_to_anchor=(0.5, 0.02),
        ))
        return figure

    def create_confidence_plot(self, windows_df: pd.DataFrame) -> Figure:
        """Create a confidence-over-time plot with color-coded labels."""

        figure = Figure(figsize=(11.0, 3.8))
        figure.patch.set_facecolor(FIGURE_BACKGROUND)
        figure.patch.set_alpha(1.0)
        figure.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.17)
        axis = figure.add_subplot(111)
        axis.set_title("Prediction Confidence", pad=14)
        axis.set_xlabel("Elapsed Time (MM:SS)")
        axis.set_ylabel("Confidence")
        axis.set_ylim(0.0, 1.0)
        axis.set_facecolor(PLOT_BACKGROUND)
        self._style_axis(axis)
        axis.grid(axis="y", linestyle="-", linewidth=0.8, alpha=0.32)
        axis.axhline(
            CONFIDENCE_THRESHOLD,
            color=THRESHOLD_COLOR,
            linestyle="--",
            linewidth=1.8,
            label=f"Threshold ({CONFIDENCE_THRESHOLD:.0%})",
        )

        if windows_df.empty:
            axis.text(0.5, 0.5, "No confidence data available", ha="center", va="center", transform=axis.transAxes)
            return figure

        elapsed_s = windows_df["elapsed_s"].to_numpy(dtype=float)
        confidence = windows_df["confidence"].to_numpy(dtype=float)
        labels = windows_df["label"].astype(str).tolist()
        display_labels = (
            windows_df["display_label"].astype(str).tolist()
            if "display_label" in windows_df.columns
            else [label.replace("_", " ").title() for label in labels]
        )
        total_duration = float(max(elapsed_s.max(), 1.0))

        if len(elapsed_s) == 1:
            axis.scatter(
                elapsed_s,
                confidence,
                color=LABEL_COLORS.get(labels[0], LABEL_COLORS["uncertain"]),
                s=32,
            )
        else:
            for index in range(len(elapsed_s) - 1):
                color = LABEL_COLORS.get(labels[index], LABEL_COLORS["uncertain"])
                axis.plot(
                    elapsed_s[index : index + 2],
                    confidence[index : index + 2],
                    color=color,
                    linewidth=2.4,
                    alpha=0.94,
                )

        scatter_colors = [LABEL_COLORS.get(label, LABEL_COLORS["uncertain"]) for label in labels]
        axis.scatter(elapsed_s, confidence, color=scatter_colors, edgecolors="white", linewidths=0.9, s=28)

        legend_labels = OrderedDict()
        for label, display_label in zip(labels, display_labels):
            if display_label not in legend_labels:
                legend_labels[display_label] = Patch(
                    facecolor=LABEL_COLORS.get(label, LABEL_COLORS["uncertain"]),
                    edgecolor="none",
                    label=display_label,
                )

        self._apply_time_axis(axis, total_duration)
        self._style_legend(axis.legend(
            [Line2D([0], [0], color=THRESHOLD_COLOR, linestyle="--", linewidth=1.8, label="Threshold")]
            + list(legend_labels.values()),
            [f"Threshold ({CONFIDENCE_THRESHOLD:.0%})"] + list(legend_labels.keys()),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.18),
            ncol=min(4, len(legend_labels) + 1),
        ))
        return figure

    def _apply_time_axis(self, axis, total_duration: float) -> None:
        """Apply regular MM:SS ticks without labeling every segment boundary."""

        total_duration = max(float(total_duration), 1.0)
        ticks = self._regular_time_ticks(total_duration)
        axis.set_xlim(0, total_duration)
        axis.set_xticks(ticks)
        axis.set_xticklabels([format_duration(value) for value in ticks], fontsize=9)
        axis.tick_params(axis="x", labelrotation=0, pad=6, colors=MUTED_COLOR)
        axis.set_xlabel("Elapsed Time (MM:SS)")

    def _style_axis(self, axis, hide_left: bool = False) -> None:
        """Apply the shared glass-dashboard plot styling."""

        axis.title.set_color(TEXT_COLOR)
        axis.title.set_fontweight("bold")
        axis.xaxis.label.set_color(MUTED_COLOR)
        axis.yaxis.label.set_color(MUTED_COLOR)
        axis.tick_params(axis="both", colors=MUTED_COLOR)
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8, alpha=0.32)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["bottom"].set_color("#243B55")
        axis.spines["left"].set_color("#243B55")
        if hide_left:
            axis.spines["left"].set_visible(False)

    def _style_legend(self, legend) -> None:
        """Style legends so they read like floating UI chips."""

        if legend is None:
            return
        legend.get_frame().set_facecolor("#111827")
        legend.get_frame().set_edgecolor("#243B55")
        legend.get_frame().set_alpha(0.96)
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)

    def _regular_time_ticks(self, total_duration: float) -> list[float]:
        """Return readable, regular time ticks for a session duration."""

        total_duration = max(float(total_duration), 1.0)
        candidate_steps = [15, 30, 60, 120, 300, 600]
        step = candidate_steps[-1]
        for candidate in candidate_steps:
            if total_duration / candidate <= 10:
                step = candidate
                break

        upper = math.floor(total_duration / step) * step
        ticks = [float(value) for value in range(0, int(upper) + 1, step)]
        if not ticks:
            ticks = [0.0]
        return ticks
