#!/usr/bin/env python3
"""
Create exploratory visualizations for the thesis dataset.

Inputs:
- Generated/manifests/dataset_manifest.csv
- Generated/audit/dataset_audit_report.csv
- Generated/combined/run_level_summary.csv
- Generated/combined/all_samples.csv
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dataset_utils import (
    DEFAULT_GENERATED_ROOT,
    PLOT_SECTIONS,
    apply_matplotlib_style,
    choose_representative_files,
    counts_from_pipe_series,
    ensure_generated_structure,
    join_values,
    load_csv,
    log,
    maybe_rotate_xticks,
    normalize_value,
    require_dependencies,
    safe_float,
    sanitize_filename,
    save_dataframe,
    save_figure,
)

try:  # pragma: no cover - import availability depends on the environment
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

try:  # pragma: no cover - import availability depends on the environment
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None  # type: ignore[assignment]


CHUNK_SIZE = 100_000


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Create exploratory plots for the thesis dataset.")
    parser.add_argument(
        "--generated",
        type=Path,
        default=DEFAULT_GENERATED_ROOT,
        help=f"Generated output root (default: {DEFAULT_GENERATED_ROOT})",
    )
    parser.add_argument(
        "--sections",
        nargs="*",
        choices=["all", *PLOT_SECTIONS],
        default=["all"],
        help="Optional subsets of plots to run.",
    )
    return parser.parse_args()


def selected_sections(section_args: list[str]) -> set[str]:
    """Normalize section selection."""
    if not section_args or "all" in section_args:
        return set(PLOT_SECTIONS)
    return set(section_args)


def numeric_series(frame: "pd.DataFrame", column: str) -> "pd.Series":
    """Return a numeric version of a DataFrame column."""
    if column not in frame.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def categorical_series(frame: "pd.DataFrame", column: str, blank_label: str = "unknown") -> "pd.Series":
    """Return a cleaned categorical Series with missing values filled."""
    if column not in frame.columns:
        return pd.Series(dtype="object")
    series = frame[column].astype(str).str.strip()
    series = series.replace({"": blank_label, "nan": blank_label, "None": blank_label})
    return series.fillna(blank_label)


def frame_series(frame: "pd.DataFrame", column: str, dtype: str = "object") -> "pd.Series":
    """Return a DataFrame column or an empty Series when missing."""
    if column not in frame.columns:
        return pd.Series(dtype=dtype)
    return frame[column]


def save_summary_table(frame: "pd.DataFrame", png_path: Path) -> None:
    """Save a CSV sidecar next to a figure."""
    csv_path = png_path.with_suffix(".csv")
    save_dataframe(frame, csv_path)


def simple_bar_plot(
    summary_df: "pd.DataFrame",
    category_col: str,
    value_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
    color: str = "#2f5d8a",
) -> None:
    """Create and save a simple bar plot with a CSV sidecar."""
    if summary_df.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots()
    ax.bar(summary_df[category_col].astype(str), summary_df[value_col], color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(category_col.replace("_", " ").title())
    if len(summary_df) > 5:
        maybe_rotate_xticks(ax, rotation=45)
    save_figure(fig, output_path)
    save_summary_table(summary_df, output_path)
    log(f"Saved plot: {output_path}")


def stacked_bar_plot(
    pivot_df: "pd.DataFrame",
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Create and save a stacked bar plot from a pivot table."""
    if pivot_df.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots()
    bottom = None
    color_cycle = ["#2f5d8a", "#d1495b", "#4c9f70", "#edae49", "#7b6d8d", "#8d99ae"]
    for index, column in enumerate(pivot_df.columns):
        values = pivot_df[column].values
        ax.bar(
            pivot_df.index.astype(str),
            values,
            bottom=bottom,
            label=str(column),
            color=color_cycle[index % len(color_cycle)],
        )
        bottom = values if bottom is None else bottom + values
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(pivot_df.index.name.replace("_", " ").title() if pivot_df.index.name else "")
    ax.legend()
    if len(pivot_df) > 4:
        maybe_rotate_xticks(ax, rotation=45)
    save_figure(fig, output_path)
    save_summary_table(pivot_df.reset_index(), output_path)
    log(f"Saved plot: {output_path}")


def grouped_bar_plot(
    pivot_df: "pd.DataFrame",
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Create and save a grouped bar plot from a pivot table."""
    if pivot_df.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    categories = pivot_df.index.astype(str).tolist()
    groups = pivot_df.columns.astype(str).tolist()
    positions = list(range(len(categories)))
    width = 0.8 / max(len(groups), 1)
    color_cycle = ["#2f5d8a", "#d1495b", "#4c9f70", "#edae49", "#7b6d8d", "#8d99ae"]

    for index, group in enumerate(groups):
        offsets = [pos + (index - (len(groups) - 1) / 2) * width for pos in positions]
        ax.bar(offsets, pivot_df[group].values, width=width, label=group, color=color_cycle[index % len(color_cycle)])

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions)
    ax.set_xticklabels(categories)
    ax.legend()
    if len(categories) > 4:
        maybe_rotate_xticks(ax, rotation=45)
    save_figure(fig, output_path)
    save_summary_table(pivot_df.reset_index(), output_path)
    log(f"Saved plot: {output_path}")


def histogram_plot(
    series: "pd.Series",
    title: str,
    xlabel: str,
    output_path: Path,
    bins: int = 30,
    color: str = "#4c9f70",
) -> None:
    """Create and save a histogram."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots()
    ax.hist(values, bins=bins, color=color, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    save_figure(fig, output_path)
    save_summary_table(pd.DataFrame({xlabel: values}), output_path)
    log(f"Saved plot: {output_path}")


def scatter_plot(
    frame: "pd.DataFrame",
    x_col: str,
    y_col: str,
    title: str,
    output_path: Path,
    color: str = "#d1495b",
) -> None:
    """Create and save a scatter plot."""
    plotting_df = pd.DataFrame(
        {
            x_col: pd.to_numeric(frame_series(frame, x_col, dtype="float64"), errors="coerce"),
            y_col: pd.to_numeric(frame_series(frame, y_col, dtype="float64"), errors="coerce"),
        }
    ).dropna()
    if plotting_df.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots()
    ax.scatter(plotting_df[x_col], plotting_df[y_col], alpha=0.7, color=color)
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    save_figure(fig, output_path)
    save_summary_table(plotting_df, output_path)
    log(f"Saved plot: {output_path}")


def boxplot_by_category(
    frame: "pd.DataFrame",
    category_col: str,
    value_col: str,
    title: str,
    output_path: Path,
) -> None:
    """Create and save a category boxplot."""
    working = pd.DataFrame(
        {
            category_col: categorical_series(frame, category_col),
            value_col: pd.to_numeric(frame_series(frame, value_col, dtype="float64"), errors="coerce"),
        }
    ).dropna()
    if working.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    grouped = []
    labels = []
    for category, group_df in working.groupby(category_col):
        values = group_df[value_col].dropna()
        if values.empty:
            continue
        grouped.append(values.values)
        labels.append(str(category))

    if not grouped:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    try:
        ax.boxplot(grouped, tick_labels=labels, patch_artist=True)
    except TypeError:
        ax.boxplot(grouped, labels=labels, patch_artist=True)
    ax.set_title(title)
    ax.set_ylabel(value_col)
    if len(labels) > 4:
        maybe_rotate_xticks(ax, rotation=45)
    save_figure(fig, output_path)
    summary_df = (
        working.groupby(category_col)[value_col]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    save_summary_table(summary_df, output_path)
    log(f"Saved plot: {output_path}")


def annotated_matrix_plot(
    matrix_df: "pd.DataFrame",
    title: str,
    output_path: Path,
    cmap: str = "Blues",
) -> None:
    """Create and save a matplotlib-only annotated matrix figure."""
    if matrix_df.empty:
        log(f"Skipping empty plot: {output_path.name}")
        return

    fig, ax = plt.subplots(figsize=(max(8, len(matrix_df.columns) * 1.1), max(6, len(matrix_df.index) * 0.7)))
    image = ax.imshow(matrix_df.values, aspect="auto", cmap=cmap)
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    ax.set_xticks(range(len(matrix_df.columns)))
    ax.set_yticks(range(len(matrix_df.index)))
    ax.set_xticklabels(matrix_df.columns.astype(str))
    ax.set_yticklabels(matrix_df.index.astype(str))
    maybe_rotate_xticks(ax, rotation=45)

    for row_index in range(len(matrix_df.index)):
        for col_index in range(len(matrix_df.columns)):
            ax.text(col_index, row_index, f"{matrix_df.iloc[row_index, col_index]:.0f}", ha="center", va="center")

    save_figure(fig, output_path)
    save_summary_table(matrix_df.reset_index(), output_path)
    log(f"Saved plot: {output_path}")


def count_summary(frame: "pd.DataFrame", column: str, value_name: str = "count") -> "pd.DataFrame":
    """Build a count summary table for a categorical column."""
    series = categorical_series(frame, column)
    summary = series.value_counts(dropna=False).rename_axis(column).reset_index(name=value_name)
    return summary


def sum_summary(frame: "pd.DataFrame", group_col: str, value_col: str, output_name: str) -> "pd.DataFrame":
    """Build a grouped sum summary table."""
    working = pd.DataFrame(
        {
            group_col: categorical_series(frame, group_col),
            value_col: pd.to_numeric(frame_series(frame, value_col, dtype="float64"), errors="coerce"),
        }
    )
    summary = working.groupby(group_col, dropna=False)[value_col].sum(min_count=1).reset_index(name=output_name)
    return summary.sort_values(output_name, ascending=False).reset_index(drop=True)


def pivot_count(frame: "pd.DataFrame", index_col: str, column_col: str) -> "pd.DataFrame":
    """Create a count pivot table."""
    working = pd.DataFrame(
        {
            index_col: categorical_series(frame, index_col),
            column_col: categorical_series(frame, column_col),
            "_count": 1,
        }
    )
    pivot_df = pd.pivot_table(
        working,
        index=index_col,
        columns=column_col,
        values="_count",
        aggfunc="sum",
        fill_value=0,
    )
    return pivot_df.sort_index()


def pivot_sum(frame: "pd.DataFrame", index_col: str, column_col: str, value_col: str) -> "pd.DataFrame":
    """Create a sum pivot table."""
    working = pd.DataFrame(
        {
            index_col: categorical_series(frame, index_col),
            column_col: categorical_series(frame, column_col),
            value_col: pd.to_numeric(frame_series(frame, value_col, dtype="float64"), errors="coerce"),
        }
    )
    pivot_df = pd.pivot_table(
        working,
        index=index_col,
        columns=column_col,
        values=value_col,
        aggfunc="sum",
        fill_value=0,
    )
    return pivot_df.sort_index()


def stream_phase_counts(samples_path: Path, branch_filter: str | None = None) -> "pd.DataFrame":
    """Count sample rows by phase using chunked reads."""
    counter: Counter = Counter()
    usecols = ["dataset_branch", "phase"]
    for chunk in load_csv(samples_path, usecols=usecols, chunksize=CHUNK_SIZE):
        working = chunk.copy()
        if branch_filter is not None:
            working = working.loc[working["dataset_branch"] == branch_filter]
        phase_series = categorical_series(working, "phase")
        for phase_value, count in phase_series.value_counts().items():
            counter[str(phase_value)] += int(count)
    return pd.DataFrame({"phase": list(counter.keys()), "count": list(counter.values())}).sort_values(
        "count", ascending=False
    )


def extract_representative_samples(samples_path: Path, file_ids: set[str]) -> dict[str, "pd.DataFrame"]:
    """Extract representative sample traces in chunks from the combined all-samples CSV."""
    buckets: dict[str, list["pd.DataFrame"]] = defaultdict(list)
    if not file_ids:
        return {}

    usecols = [
        "trace_id",
        "relative_path",
        "workload",
        "dataset_branch",
        "elapsed_time_s",
        "phase",
        "power_pkg_W",
        "cpu_util_pct",
        "cpu_freq_MHz",
        "cpu_temp_C",
    ]
    for chunk in load_csv(samples_path, usecols=usecols, chunksize=CHUNK_SIZE):
        selected = chunk.loc[chunk["trace_id"].astype(str).isin(file_ids)].copy()
        if selected.empty:
            continue
        for trace_id, file_df in selected.groupby("trace_id"):
            buckets[str(trace_id)].append(file_df.copy())

    combined: dict[str, "pd.DataFrame"] = {}
    for trace_id, pieces in buckets.items():
        combined[trace_id] = pd.concat(pieces, ignore_index=True)
    return combined


def trace_plot(
    trace_df: "pd.DataFrame",
    y_col: str,
    title: str,
    output_path: Path,
    color: str = "#2f5d8a",
    phase_colored: bool = False,
) -> None:
    """Create a per-file trace plot."""
    plotting_df = pd.DataFrame(
        {
            "elapsed_time_s": pd.to_numeric(trace_df.get("elapsed_time_s"), errors="coerce"),
            y_col: pd.to_numeric(trace_df.get(y_col), errors="coerce"),
            "phase": trace_df.get("phase"),
        }
    ).dropna(subset=["elapsed_time_s", y_col])
    if plotting_df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 4.5))
    if phase_colored and "phase" in plotting_df.columns:
        phase_colors = {"warmup": "#edae49", "active": "#2f5d8a", "cooldown": "#d1495b"}
        for phase_name, phase_df in plotting_df.groupby(plotting_df["phase"].astype(str).str.lower()):
            ax.plot(
                phase_df["elapsed_time_s"],
                phase_df[y_col],
                label=phase_name,
                linewidth=1.5,
                color=phase_colors.get(phase_name, "#7b6d8d"),
            )
        ax.legend()
    else:
        ax.plot(plotting_df["elapsed_time_s"], plotting_df[y_col], linewidth=1.5, color=color)

    ax.set_title(title)
    ax.set_xlabel("elapsed_time_s")
    ax.set_ylabel(y_col)
    save_figure(fig, output_path)
    save_summary_table(plotting_df, output_path)
    log(f"Saved plot: {output_path}")


def generate_overview(manifest_df: "pd.DataFrame", paths: dict[str, Path]) -> None:
    """Generate overview plots."""
    overview_dir = paths["overview"]

    simple_bar_plot(
        count_summary(manifest_df, "dataset_branch"),
        "dataset_branch",
        "count",
        "Number of CSV files by dataset branch",
        "File count",
        overview_dir / "files_by_branch.png",
    )
    simple_bar_plot(
        count_summary(manifest_df, "workload"),
        "workload",
        "count",
        "Number of CSV files by workload",
        "File count",
        overview_dir / "files_by_workload.png",
    )
    grouped_bar_plot(
        pivot_count(manifest_df, "workload", "dataset_branch"),
        "Number of CSV files by workload split by branch",
        "File count",
        overview_dir / "files_by_workload_split_by_branch.png",
    )
    simple_bar_plot(
        sum_summary(manifest_df, "workload", "duration_s", "total_duration_s"),
        "workload",
        "total_duration_s",
        "Total monitored duration by workload",
        "Total duration (s)",
        overview_dir / "duration_by_workload.png",
    )
    simple_bar_plot(
        sum_summary(manifest_df, "workload", "row_count", "total_rows"),
        "workload",
        "total_rows",
        "Total row count by workload",
        "Row count",
        overview_dir / "rows_by_workload.png",
    )
    simple_bar_plot(
        sum_summary(manifest_df, "dataset_branch", "duration_s", "total_duration_s"),
        "dataset_branch",
        "total_duration_s",
        "Total monitored duration by branch",
        "Total duration (s)",
        overview_dir / "duration_by_branch.png",
    )
    simple_bar_plot(
        sum_summary(manifest_df, "dataset_branch", "row_count", "total_rows"),
        "dataset_branch",
        "total_rows",
        "Total row count by branch",
        "Row count",
        overview_dir / "rows_by_branch.png",
    )

    workload_resolution = pivot_count(manifest_df, "workload", "resolution")
    annotated_matrix_plot(
        workload_resolution,
        "File counts by workload x resolution",
        overview_dir / "heatmap_workload_x_resolution.png",
    )
    workload_branch_duration = pivot_sum(manifest_df, "workload", "dataset_branch", "duration_s")
    annotated_matrix_plot(
        workload_branch_duration,
        "Total duration by workload x branch",
        overview_dir / "heatmap_duration_workload_x_branch.png",
        cmap="Greens",
    )


def generate_distribution_plots(
    manifest_df: "pd.DataFrame",
    run_summary_df: "pd.DataFrame",
    paths: dict[str, Path],
) -> None:
    """Generate global distribution-style plots."""
    distributions_dir = paths["distributions"]

    histogram_plot(
        numeric_series(manifest_df, "duration_s"),
        "Run duration distribution",
        "duration_s",
        distributions_dir / "duration_distribution.png",
    )
    histogram_plot(
        numeric_series(manifest_df, "row_count"),
        "Row count distribution",
        "row_count",
        distributions_dir / "row_count_distribution.png",
    )
    histogram_plot(
        numeric_series(manifest_df, "median_dt_s"),
        "Sampling interval distribution",
        "median_dt_s",
        distributions_dir / "sampling_interval_distribution.png",
    )
    histogram_plot(
        numeric_series(run_summary_df, "mean_power_pkg_W"),
        "Run-level mean package power distribution",
        "mean_power_pkg_W",
        distributions_dir / "mean_package_power_distribution.png",
    )
    boxplot_by_category(
        run_summary_df,
        "workload",
        "mean_power_pkg_W",
        "Run-level mean package power by workload",
        distributions_dir / "boxplot_mean_package_power_by_workload.png",
    )


def generate_diagnostics(
    manifest_df: "pd.DataFrame",
    audit_df: "pd.DataFrame",
    run_summary_df: "pd.DataFrame",
    paths: dict[str, Path],
) -> None:
    """Generate audit and diagnostic plots."""
    diagnostics_dir = paths["diagnostics"]

    pass_fail_df = pd.DataFrame(
        {
            "audit_status": ["pass", "fail"],
            "count": [
                int(audit_df["overall_pass"].sum()),
                int((~audit_df["overall_pass"]).sum()),
            ],
        }
    )
    simple_bar_plot(
        pass_fail_df,
        "audit_status",
        "count",
        "Files passing vs failing audit",
        "File count",
        diagnostics_dir / "audit_pass_vs_fail.png",
        color="#d1495b",
    )

    issue_counter = counts_from_pipe_series(audit_df["issue_types"])
    issue_df = pd.DataFrame({"issue_type": list(issue_counter.keys()), "count": list(issue_counter.values())})
    issue_df = issue_df.sort_values("count", ascending=False).reset_index(drop=True)
    simple_bar_plot(
        issue_df,
        "issue_type",
        "count",
        "Audit issue counts by type",
        "Issue count",
        diagnostics_dir / "audit_issue_counts_by_type.png",
        color="#7b6d8d",
    )

    blank_counter = counts_from_pipe_series(audit_df["blank_metadata_fields"])
    blank_df = pd.DataFrame({"metadata_field": list(blank_counter.keys()), "count": list(blank_counter.values())})
    blank_df = blank_df.sort_values("count", ascending=False).reset_index(drop=True)
    simple_bar_plot(
        blank_df,
        "metadata_field",
        "count",
        "Files with blank metadata by field",
        "File count",
        diagnostics_dir / "blank_metadata_by_field.png",
        color="#edae49",
    )

    scatter_plot(
        manifest_df,
        "duration_s",
        "row_count",
        "Duration vs row count",
        diagnostics_dir / "scatter_duration_vs_row_count.png",
    )
    scatter_plot(
        manifest_df,
        "mean_dt_s",
        "duration_s",
        "Mean dt vs duration",
        diagnostics_dir / "scatter_mean_dt_vs_duration.png",
    )

    ffmpeg_matrix = pivot_count(
        run_summary_df.loc[run_summary_df["dataset_branch"] == "ffmpeg"].copy(),
        "task_type",
        "input_codec",
    )
    annotated_matrix_plot(
        ffmpeg_matrix,
        "File counts by task_type x input_codec",
        diagnostics_dir / "heatmap_task_type_x_input_codec.png",
        cmap="Oranges",
    )


def generate_manual_views(
    manifest_df: "pd.DataFrame",
    run_summary_df: "pd.DataFrame",
    samples_path: Path,
    paths: dict[str, Path],
) -> None:
    """Generate manual-branch plots."""
    manual_dir = paths["manual"]
    manual_manifest = manifest_df.loc[manifest_df["dataset_branch"] == "manual"].copy()
    manual_runs = run_summary_df.loc[run_summary_df["dataset_branch"] == "manual"].copy()

    simple_bar_plot(
        count_summary(manual_manifest, "workload"),
        "workload",
        "count",
        "Manual sessions per workload",
        "Session count",
        manual_dir / "manual_sessions_by_workload.png",
    )
    simple_bar_plot(
        sum_summary(manual_manifest, "workload", "duration_s", "total_duration_s"),
        "workload",
        "total_duration_s",
        "Manual monitored duration by workload",
        "Total duration (s)",
        manual_dir / "manual_duration_by_workload.png",
    )
    simple_bar_plot(
        sum_summary(manual_manifest, "workload", "row_count", "total_rows"),
        "workload",
        "total_rows",
        "Manual row count by workload",
        "Row count",
        manual_dir / "manual_rows_by_workload.png",
    )
    simple_bar_plot(
        count_summary(manual_manifest, "app_name"),
        "app_name",
        "count",
        "Manual sessions by app_name",
        "Session count",
        manual_dir / "manual_sessions_by_app_name.png",
    )
    simple_bar_plot(
        count_summary(manual_manifest, "resolution"),
        "resolution",
        "count",
        "Manual sessions by resolution",
        "Session count",
        manual_dir / "manual_sessions_by_resolution.png",
    )
    boxplot_by_category(
        manual_runs,
        "workload",
        "mean_power_pkg_W",
        "Manual run-level mean package power by workload",
        manual_dir / "manual_boxplot_power_by_workload.png",
    )
    boxplot_by_category(
        manual_runs,
        "workload",
        "duration_s",
        "Manual duration by workload",
        manual_dir / "manual_boxplot_duration_by_workload.png",
    )
    stacked_bar_plot(
        pivot_count(manual_runs, "workload", "source_dataset"),
        "Manual workloads by source_dataset",
        "Session count",
        manual_dir / "manual_workloads_by_source_dataset.png",
    )
    manual_phase_counts = stream_phase_counts(samples_path, branch_filter="manual")
    simple_bar_plot(
        manual_phase_counts,
        "phase",
        "count",
        "Manual sample counts by phase",
        "Sample count",
        manual_dir / "manual_phase_counts.png",
        color="#4c9f70",
    )


def generate_ffmpeg_views(
    manifest_df: "pd.DataFrame",
    run_summary_df: "pd.DataFrame",
    paths: dict[str, Path],
) -> None:
    """Generate ffmpeg-branch plots."""
    ffmpeg_dir = paths["ffmpeg"]
    ffmpeg_manifest = manifest_df.loc[manifest_df["dataset_branch"] == "ffmpeg"].copy()
    ffmpeg_runs = run_summary_df.loc[run_summary_df["dataset_branch"] == "ffmpeg"].copy()

    simple_bar_plot(
        count_summary(ffmpeg_manifest, "source_id"),
        "source_id",
        "count",
        "FFmpeg files by source_id",
        "File count",
        ffmpeg_dir / "ffmpeg_files_by_source_id.png",
    )
    simple_bar_plot(
        count_summary(ffmpeg_manifest, "task_type"),
        "task_type",
        "count",
        "FFmpeg files by task_type",
        "File count",
        ffmpeg_dir / "ffmpeg_files_by_task_type.png",
    )
    simple_bar_plot(
        count_summary(ffmpeg_manifest, "input_codec"),
        "input_codec",
        "count",
        "FFmpeg files by input_codec",
        "File count",
        ffmpeg_dir / "ffmpeg_files_by_input_codec.png",
    )
    simple_bar_plot(
        count_summary(ffmpeg_manifest, "resolution"),
        "resolution",
        "count",
        "FFmpeg files by resolution",
        "File count",
        ffmpeg_dir / "ffmpeg_files_by_resolution.png",
    )
    simple_bar_plot(
        sum_summary(ffmpeg_manifest, "task_type", "duration_s", "total_duration_s"),
        "task_type",
        "total_duration_s",
        "FFmpeg monitored duration by task_type",
        "Total duration (s)",
        ffmpeg_dir / "ffmpeg_duration_by_task_type.png",
    )
    boxplot_by_category(
        ffmpeg_runs,
        "task_type",
        "mean_power_pkg_W",
        "FFmpeg mean package power by task_type",
        ffmpeg_dir / "ffmpeg_boxplot_power_by_task_type.png",
    )
    boxplot_by_category(
        ffmpeg_runs,
        "input_codec",
        "mean_power_pkg_W",
        "FFmpeg mean package power by input_codec",
        ffmpeg_dir / "ffmpeg_boxplot_power_by_input_codec.png",
    )
    boxplot_by_category(
        ffmpeg_runs,
        "resolution",
        "mean_power_pkg_W",
        "FFmpeg mean package power by resolution",
        ffmpeg_dir / "ffmpeg_boxplot_power_by_resolution.png",
    )
    grouped_bar_plot(
        pivot_count(ffmpeg_manifest, "source_id", "task_type"),
        "FFmpeg file count by source_id and task_type",
        "File count",
        ffmpeg_dir / "ffmpeg_grouped_source_id_x_task_type.png",
    )
    grouped_bar_plot(
        pivot_count(ffmpeg_manifest, "resolution", "task_type"),
        "FFmpeg file count by resolution and task_type",
        "File count",
        ffmpeg_dir / "ffmpeg_grouped_resolution_x_task_type.png",
    )
    grouped_bar_plot(
        pivot_count(ffmpeg_manifest, "input_codec", "task_type"),
        "FFmpeg file count by input_codec and task_type",
        "File count",
        ffmpeg_dir / "ffmpeg_grouped_input_codec_x_task_type.png",
    )


def generate_per_workload_traces(
    run_summary_df: "pd.DataFrame",
    samples_path: Path,
    paths: dict[str, Path],
) -> None:
    """Generate representative per-file trace plots."""
    per_workload_dir = paths["per_workload"]
    candidates = run_summary_df.loc[run_summary_df["workload"].fillna("").astype(str).str.strip() != ""].copy()
    representative_df = choose_representative_files(candidates, "workload", max_files_per_group=3)
    if representative_df.empty:
        log("No representative files available for trace plotting.")
        return

    save_dataframe(representative_df, per_workload_dir / "representative_trace_files.csv")
    traces = extract_representative_samples(samples_path, set(representative_df["trace_id"].astype(str)))

    metric_specs = [
        ("power_pkg_W", "Package power trace", "#2f5d8a", False),
        ("cpu_util_pct", "CPU utilization trace", "#d1495b", False),
        ("cpu_freq_MHz", "CPU frequency trace", "#4c9f70", False),
        ("cpu_temp_C", "CPU temperature trace", "#edae49", False),
        ("power_pkg_W", "Package power trace by phase", "#2f5d8a", True),
    ]

    for _, row in representative_df.iterrows():
        trace_id = str(row["trace_id"])
        trace_df = traces.get(trace_id)
        if trace_df is None or trace_df.empty:
            continue

        workload_name = sanitize_filename(str(row["workload"]), fallback="workload")
        file_stub = sanitize_filename(Path(str(row["relative_path"])).stem, fallback=trace_id)
        workload_dir = per_workload_dir / workload_name
        workload_dir.mkdir(parents=True, exist_ok=True)

        for metric_name, title_prefix, color, phase_colored in metric_specs:
            if metric_name not in trace_df.columns:
                continue
            suffix = f"{metric_name}_phase" if phase_colored else metric_name
            output_path = workload_dir / f"{file_stub}__{suffix}.png"
            trace_plot(
                trace_df,
                metric_name,
                f"{title_prefix}: {row['relative_path']}",
                output_path,
                color=color,
                phase_colored=phase_colored,
            )


def load_required_inputs(generated_root: Path) -> tuple["pd.DataFrame", "pd.DataFrame", "pd.DataFrame", Path]:
    """Load all required generated inputs."""
    manifest_path = generated_root / "manifests" / "dataset_manifest.csv"
    audit_path = generated_root / "audit" / "dataset_audit_report.csv"
    run_summary_path = generated_root / "combined" / "run_level_summary.csv"
    samples_path = generated_root / "combined" / "all_samples.csv"

    for required_path in [manifest_path, audit_path, run_summary_path, samples_path]:
        if not required_path.exists():
            raise SystemExit(f"Required generated file is missing: {required_path}")

    manifest_df = load_csv(manifest_path)
    audit_df = load_csv(audit_path)
    run_summary_df = load_csv(run_summary_path)
    return manifest_df, audit_df, run_summary_df, samples_path


def main() -> None:
    """Entry point."""
    args = parse_args()
    require_dependencies("pandas", "matplotlib")
    paths = ensure_generated_structure(args.generated)
    apply_matplotlib_style()

    manifest_df, audit_df, run_summary_df, samples_path = load_required_inputs(args.generated)
    sections = selected_sections(args.sections)

    log(f"Visualization sections selected: {join_values(sorted(sections))}")

    if "overview" in sections:
        generate_overview(manifest_df, paths)
    if "distributions" in sections:
        generate_distribution_plots(manifest_df, run_summary_df, paths)
    if "diagnostics" in sections:
        generate_diagnostics(manifest_df, audit_df, run_summary_df, paths)
    if "manual" in sections:
        generate_manual_views(manifest_df, run_summary_df, samples_path, paths)
    if "ffmpeg" in sections:
        generate_ffmpeg_views(manifest_df, run_summary_df, paths)
    if "per_workload" in sections:
        generate_per_workload_traces(run_summary_df, samples_path, paths)

    log(f"Saved visualizations under: {paths['visualizations']}")


if __name__ == "__main__":
    main()
