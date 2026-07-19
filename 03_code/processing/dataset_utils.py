#!/usr/bin/env python3
"""
Shared helpers for the thesis dataset toolkit.

This module centralizes:
- release-relative default paths
- release-tier output-folder creation
- dependency checks
- CSV and metadata helpers
- small plotting utilities

The raw dataset is always treated as read-only. Generated artifacts are
written under the configured data and results roots.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

try:  # pragma: no cover - import availability depends on the environment
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:  # pragma: no cover - import availability depends on the environment
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

try:  # pragma: no cover - import availability depends on the environment
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None  # type: ignore[assignment]


CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get("VIDEORAPL_DATA_ROOT", CODE_ROOT / ".." / "01_data")
).expanduser().resolve()
RESULTS_ROOT = Path(
    os.environ.get("VIDEORAPL_RESULTS_ROOT", CODE_ROOT / ".." / "02_results")
).expanduser().resolve()

DEFAULT_DATA_ROOT = DATA_ROOT / "raw"
DEFAULT_GENERATED_ROOT = DATA_ROOT

BRANCHES = ("ffmpeg", "manual")
BRANCH_DIRECTORIES = {
    "ffmpeg": "controlled_ffmpeg",
    "manual": "manual_sessions",
}
BRANCH_ALL = "all"

EXPECTED_COLUMNS = [
    "timestamp_iso",
    "elapsed_s",
    "sample_index",
    "run_id",
    "workload",
    "source_id",
    "source_dataset",
    "phase",
    "app_name",
    "task_type",
    "is_video_workload",
    "input_codec",
    "output_codec",
    "resolution",
    "output_mode",
    "ffmpeg_stream_loop",
    "run_limit_mode",
    "terminated_early",
    "energy_pkg_J",
    "energy_core_J",
    "energy_uncore_J",
    "energy_dram_J",
    "delta_energy_pkg_J",
    "delta_energy_core_J",
    "delta_energy_uncore_J",
    "delta_energy_dram_J",
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
    "mem_percent",
    "status",
]

CONSTANT_METADATA_COLUMNS = [
    "run_id",
    "workload",
    "source_id",
    "source_dataset",
    "app_name",
    "task_type",
    "is_video_workload",
    "input_codec",
    "output_codec",
    "resolution",
    "output_mode",
    "ffmpeg_stream_loop",
    "run_limit_mode",
    "terminated_early",
]

BLANK_METADATA_ERROR_FIELDS = [
    "run_id",
    "workload",
    "source_dataset",
]

BLANK_METADATA_WARNING_FIELDS = [
    "source_id",
    "app_name",
    "task_type",
    "resolution",
    "output_mode",
]

DELTA_COLUMNS = [
    "delta_energy_pkg_J",
    "delta_energy_core_J",
    "delta_energy_uncore_J",
    "delta_energy_dram_J",
]

POWER_COLUMNS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
]

ENERGY_COLUMNS = [
    "energy_pkg_J",
    "energy_core_J",
    "energy_uncore_J",
    "energy_dram_J",
]

NUMERIC_SUMMARY_COLUMNS = [
    "energy_pkg_J",
    "energy_core_J",
    "energy_uncore_J",
    "energy_dram_J",
    "delta_energy_pkg_J",
    "delta_energy_core_J",
    "delta_energy_uncore_J",
    "delta_energy_dram_J",
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
    "mem_percent",
]

PLOT_SECTIONS = (
    "overview",
    "ffmpeg",
    "manual",
    "distributions",
    "diagnostics",
    "per_workload",
)

PHASE_ORDER = ["warmup", "active", "cooldown"]

README_TEXT = """Generated thesis dataset outputs
================================

This folder is created by the dataset toolkit scripts.

Subfolders
----------
audit/
  File-level audit reports, warnings, and review lists.

manifests/
  One-row-per-file manifest tables for dataset inventory and metadata review.

combined/
  Analysis-ready combined CSV files built from audited inputs.

visualizations/
  Saved PNG figures and plot-summary CSV files.

visualizations/overview/
  Whole-dataset summary plots.

visualizations/ffmpeg/
  FFmpeg-only plots.

visualizations/manual/
  Manual-session-only plots.

visualizations/distributions/
  Histograms, boxplots, and distribution-style summaries.

visualizations/per_workload/
  Representative per-file trace plots for key workloads.

visualizations/diagnostics/
  Audit and consistency diagnostic plots.

logs/
  JSON summaries and small run logs produced by the scripts.

Recommended run order
---------------------
1. audit_collected_traces.py
2. combine_collected_traces.py
3. visualize_dataset.py
"""


def require_dependencies(*dependency_names: str) -> None:
    """Raise a friendly error when required optional dependencies are missing."""
    available = {
        "numpy": np is not None,
        "pandas": pd is not None,
        "matplotlib": plt is not None,
    }
    missing = [name for name in dependency_names if not available.get(name, False)]
    if not missing:
        return

    joined = ", ".join(sorted(missing))
    raise RuntimeError(
        f"Missing required dependency/dependencies: {joined}. "
        "Install the requested libraries in the Python environment used to run this script."
    )


def log(message: str) -> None:
    """Print a progress log line."""
    print(f"[dataset-toolkit] {message}")


def parse_bool_arg(value: str | bool) -> bool:
    """Parse true/false style command-line values."""
    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()
    truthy = {"1", "true", "t", "yes", "y", "on"}
    falsy = {"0", "false", "f", "no", "n", "off"}

    if normalized in truthy:
        return True
    if normalized in falsy:
        return False

    raise argparse.ArgumentTypeError(
        "Expected a boolean value such as true/false, yes/no, or 1/0."
    )


def ensure_generated_structure(generated_root: Path) -> dict[str, Path]:
    """Create the release-aligned output tree used by the toolkit."""
    metadata_root = generated_root / "metadata"
    figures_root = RESULTS_ROOT / "figures"
    paths = {
        "root": generated_root,
        "audit": metadata_root,
        "manifests": metadata_root,
        "combined": generated_root / "derived",
        "visualizations": figures_root,
        "overview": figures_root / "overview",
        "ffmpeg": figures_root / "ffmpeg",
        "manual": figures_root / "manual",
        "distributions": figures_root / "distributions",
        "per_workload": figures_root / "per_workload",
        "diagnostics": figures_root / "diagnostics",
        "logs": metadata_root / "logs",
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    return paths


def write_generated_readme(generated_root: Path) -> Path:
    """Write a small README describing the generated outputs."""
    readme_path = generated_root / "README.txt"
    readme_path.parent.mkdir(parents=True, exist_ok=True)
    readme_path.write_text(README_TEXT, encoding="utf-8")
    return readme_path


def selected_branches(branch: str) -> list[str]:
    """Normalize a branch selection into a list of branch names."""
    normalized = branch.strip().lower()
    if normalized == BRANCH_ALL:
        return list(BRANCHES)
    if normalized not in BRANCHES:
        raise ValueError(f"Unsupported branch: {branch}")
    return [normalized]


def relative_data_path(file_path: Path, raw_root: Path) -> str:
    """Return a stable POSIX-style path relative to the raw Data root."""
    return file_path.relative_to(raw_root).as_posix()


def discover_csv_files(raw_root: Path, branch: str = BRANCH_ALL) -> list[tuple[str, Path]]:
    """Discover CSV files under the requested branch or branches."""
    files: list[tuple[str, Path]] = []
    for branch_name in selected_branches(branch):
        branch_root = raw_root / BRANCH_DIRECTORIES[branch_name]
        if not branch_root.exists():
            continue
        for file_path in sorted(branch_root.rglob("*.csv")):
            files.append((branch_name, file_path))
    return files


def detect_utf8_bom(file_path: Path) -> bool:
    """Return True when the file starts with a UTF-8 BOM."""
    with file_path.open("rb") as handle:
        first_bytes = handle.read(3)
    return first_bytes == b"\xef\xbb\xbf"


def read_header(file_path: Path) -> list[str]:
    """Read the first CSV header row using UTF-8 with BOM support."""
    with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        return next(reader, [])


def load_csv(file_path: Path, **kwargs: Any) -> "pd.DataFrame":
    """Load a CSV with the toolkit defaults."""
    require_dependencies("pandas")
    read_kwargs = {
        "encoding": "utf-8-sig",
        "low_memory": False,
        # Keep literal tokens like "null" as text (metadata category),
        # while still treating truly empty cells as missing.
        "keep_default_na": False,
        "na_values": [""],
    }
    read_kwargs.update(kwargs)
    return pd.read_csv(file_path, **read_kwargs)


def save_dataframe(frame: "pd.DataFrame", output_path: Path) -> None:
    """Save a DataFrame with UTF-8 BOM for Windows-friendly CSV viewing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")


def write_json(data: dict[str, Any], output_path: Path) -> None:
    """Write JSON with a stable, readable format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def stable_file_id(relative_path: str) -> str:
    """Create a stable short ID from a file's relative path."""
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()
    return f"file_{digest[:16]}"


def file_sha1(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash file content for duplicate-content detection."""
    digest = hashlib.sha1()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize_value(value: Any) -> str:
    """Normalize values to a clean string for comparison and reporting."""
    if value is None:
        return ""

    text = str(value).strip()
    if text.lower() in {"", "nan", "nat", "none"}:
        return ""
    return text


def normalized_unique_values(series: "pd.Series", drop_blank: bool = True) -> list[str]:
    """Return sorted unique string values from a pandas Series."""
    values = [normalize_value(item) for item in series.tolist()]
    if drop_blank:
        values = [item for item in values if item]
    return sorted(dict.fromkeys(values))


def first_non_blank(series: "pd.Series", default: str = "") -> str:
    """Return the first non-blank value from a Series as a string."""
    for value in series.tolist():
        normalized = normalize_value(value)
        if normalized:
            return normalized
    return default


def join_values(values: Sequence[str], empty_value: str = "") -> str:
    """Join values into a readable pipe-separated string."""
    cleaned = [normalize_value(item) for item in values if normalize_value(item)]
    if not cleaned:
        return empty_value
    return " | ".join(cleaned)


def safe_float(value: Any) -> float | None:
    """Convert values to float while preserving missing values as None."""
    if value is None:
        return None
    text = normalize_value(value)
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN check without importing math
        return None
    return number


def numeric_series(series: "pd.Series") -> "pd.Series":
    """Convert a Series to numeric with invalid entries coerced to NaN."""
    require_dependencies("pandas")
    return pd.to_numeric(series, errors="coerce")


def series_mean(series: "pd.Series") -> float | None:
    """Return the mean of a numeric-like Series."""
    numeric = numeric_series(series)
    value = numeric.mean(skipna=True)
    return safe_float(value)


def series_std(series: "pd.Series") -> float | None:
    """Return the standard deviation of a numeric-like Series."""
    numeric = numeric_series(series)
    value = numeric.std(skipna=True)
    return safe_float(value)


def series_first(series: "pd.Series") -> float | None:
    """Return the first valid numeric value in a Series."""
    numeric = numeric_series(series).dropna()
    if numeric.empty:
        return None
    return safe_float(numeric.iloc[0])


def series_last(series: "pd.Series") -> float | None:
    """Return the last valid numeric value in a Series."""
    numeric = numeric_series(series).dropna()
    if numeric.empty:
        return None
    return safe_float(numeric.iloc[-1])


def series_sum(series: "pd.Series") -> float | None:
    """Return the sum of a numeric-like Series."""
    numeric = numeric_series(series)
    value = numeric.sum(skipna=True)
    return safe_float(value)


def split_pipe_values(value: Any) -> list[str]:
    """Split the toolkit's pipe-separated values into a clean list."""
    text = normalize_value(value)
    if not text:
        return []
    parts = [part.strip() for part in text.split("|")]
    return [part for part in parts if part]


def sanitize_filename(value: str, fallback: str = "item") -> str:
    """Make a filesystem-safe filename fragment."""
    text = normalize_value(value)
    if not text:
        return fallback
    text = text.replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._")
    return text or fallback


def choose_representative_files(
    manifest_df: "pd.DataFrame",
    group_column: str,
    max_files_per_group: int = 3,
) -> "pd.DataFrame":
    """
    Choose representative files per group.

    The selection prefers the shortest, median-duration, and longest files
    where possible.
    """
    require_dependencies("pandas")
    if manifest_df.empty or group_column not in manifest_df.columns:
        return manifest_df.iloc[0:0].copy()

    rows: list["pd.DataFrame"] = []
    for _, group_df in manifest_df.groupby(group_column, dropna=False):
        working = group_df.copy()
        working["duration_s_numeric"] = pd.to_numeric(
            working.get("duration_s"), errors="coerce"
        )
        working = working.sort_values(
            by=["duration_s_numeric", "row_count", "relative_path"],
            ascending=[True, True, True],
            na_position="last",
        ).reset_index(drop=True)
        if working.empty:
            continue

        candidate_indexes = {0, len(working) // 2, len(working) - 1}
        selected = working.iloc[sorted(candidate_indexes)].drop_duplicates(
            subset=["relative_path"]
        )
        if len(selected) < max_files_per_group:
            remaining = working.loc[
                ~working["relative_path"].isin(selected["relative_path"])
            ].head(max_files_per_group - len(selected))
            selected = pd.concat([selected, remaining], ignore_index=True)

        rows.append(selected.head(max_files_per_group).drop(columns=["duration_s_numeric"]))

    if not rows:
        return manifest_df.iloc[0:0].copy()

    return pd.concat(rows, ignore_index=True)


def load_generated_table(generated_root: Path, relative_path: str) -> "pd.DataFrame":
    """Load a generated CSV by path relative to the Generated root."""
    return load_csv(generated_root / relative_path)


def save_plot_dataframe(frame: "pd.DataFrame", output_path: Path) -> None:
    """Save a plotting summary table."""
    save_dataframe(frame, output_path)


def apply_matplotlib_style() -> None:
    """Apply a clean plotting style suitable for thesis figures."""
    require_dependencies("matplotlib")
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.figsize": (10.0, 6.0),
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: Any, output_path: Path, dpi: int = 220) -> None:
    """Save a matplotlib figure with a thesis-friendly DPI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def maybe_rotate_xticks(ax: Any, rotation: int = 45) -> None:
    """Rotate x tick labels when the axis is categorical."""
    for label in ax.get_xticklabels():
        label.set_rotation(rotation)
        label.set_ha("right")


def counts_from_pipe_series(series: "pd.Series") -> Counter:
    """Count tokens stored as pipe-separated strings."""
    counter: Counter = Counter()
    for value in series.fillna("").astype(str):
        for token in split_pipe_values(value):
            counter[token] += 1
    return counter


def ensure_columns(frame: "pd.DataFrame", columns: Sequence[str]) -> "pd.DataFrame":
    """Ensure the given columns exist in the DataFrame."""
    require_dependencies("pandas")
    working = frame.copy()
    for column in columns:
        if column not in working.columns:
            working[column] = pd.NA
    return working


def non_empty_frame(columns: Sequence[str]) -> "pd.DataFrame":
    """Create an empty DataFrame with the requested columns."""
    require_dependencies("pandas")
    return pd.DataFrame(columns=list(columns))


def exit_with_error(message: str, exit_code: int = 1) -> None:
    """Print a clean error and exit."""
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)
