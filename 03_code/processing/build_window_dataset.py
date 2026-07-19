#!/usr/bin/env python3
"""
Build the final modeling-preparation window dataset for the thesis project.

This script reads the combined sample-level dataset, keeps active-phase rows
only, cleans the selected modeling channels, builds fixed-size overlapping
windows within each file, and exports:

- raw sequence windows (`window_sequences.npz`)
- channel order (`window_channel_names.json`)
- engineered tabular window features (`window_features.csv`)
- per-window metadata manifest (`window_manifest.csv`)
- a readable build log (`window_build_log.txt`)
- a JSON summary (`window_build_summary.json`)

The source CSV is treated as read-only and is never modified.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get("VIDEORAPL_DATA_ROOT", CODE_ROOT / ".." / "01_data")
).expanduser().resolve()
INPUT_CSV = DATA_ROOT / "derived" / "all_samples.csv"
OUTPUT_ROOT = DATA_ROOT / "processed"

WINDOW_LENGTH_S = 5
WINDOW_OVERLAP = 0.5
RATIO_EPSILON = 1e-6

LOG_FILENAME = "window_build_log.txt"
SUMMARY_FILENAME = "window_build_summary.json"
SEQUENCES_FILENAME = "window_sequences.npz"
CHANNEL_NAMES_FILENAME = "window_channel_names.json"
FEATURES_FILENAME = "window_features.csv"
MANIFEST_FILENAME = "window_manifest.csv"

MODELING_CHANNELS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
]

PRESERVED_METADATA_COLUMNS = [
    "trace_id",
    "dataset_branch",
    "workload",
    "task_type",
    "input_codec",
    "output_codec",
    "resolution",
    "source_id",
    "source_dataset",
    "run_limit_mode",
    "terminated_early",
    "output_mode",
]

WINDOW_POSITION_COLUMNS = [
    "window_id",
    "window_index_within_file",
    "window_start_row",
    "window_end_row",
    "window_start_elapsed_s",
    "window_end_elapsed_s",
    "n_samples_in_window",
    "window_duration_s",
]

CHANNEL_FEATURES = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "p10",
    "p90",
    "iqr",
    "slope",
    "last_minus_first",
    "mean_abs_diff",
]

RATIO_FEATURES = [
    "mean_core_to_pkg_ratio",
    "std_core_to_pkg_ratio",
    "mean_uncore_to_pkg_ratio",
    "std_uncore_to_pkg_ratio",
    "mean_dram_to_pkg_ratio",
    "std_dram_to_pkg_ratio",
]

TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}
FALSE_VALUES = {"0", "false", "f", "no", "n", "off"}
MISSING_TEXT_VALUES = {"", "nan", "none", "null", "<na>"}


def setup_logger(output_root: Path, input_csv: Path) -> logging.Logger:
    """Create a readable file logger and mirror high-level progress to stdout."""
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / LOG_FILENAME

    logger = logging.getLogger("window-build")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream_handler)

    logger.info("Starting window dataset build.")
    logger.info("Input CSV: %s", input_csv)
    logger.info("Output root: %s", output_root)
    logger.info("Log file: %s", log_path)
    return logger


def require_columns(frame: pd.DataFrame, required_columns: list[str]) -> None:
    """Raise a clear error when required source columns are missing."""
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise KeyError(f"Input CSV is missing required columns: {missing_text}")


def first_non_blank(series: pd.Series) -> Any:
    """Return the first meaningful value from a Series, or pd.NA if none exists."""
    for value in series:
        if pd.isna(value):
            continue
        if isinstance(value, (np.bool_, bool)):
            return bool(value)
        text = str(value).strip()
        if text.lower() in MISSING_TEXT_VALUES:
            continue
        return value.item() if hasattr(value, "item") else value
    return pd.NA


def normalize_optional_bool(value: Any) -> Any:
    """Convert bool-like values to True/False when possible, otherwise keep missing."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    if text in MISSING_TEXT_VALUES:
        return pd.NA
    return value


def normalize_category_value(value: Any) -> str:
    """Normalize values for deterministic summary count dictionaries."""
    if pd.isna(value):
        return "missing"
    if isinstance(value, (np.bool_, bool)):
        return "True" if bool(value) else "False"

    text = str(value).strip()
    if text.lower() in MISSING_TEXT_VALUES:
        return "missing"
    lowered = text.lower()
    if lowered in TRUE_VALUES:
        return "True"
    if lowered in FALSE_VALUES:
        return "False"
    return text


def sort_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic sorting within and across files."""
    return frame.sort_values(
        by=["trace_id", "elapsed_time_s", "sample_index", "_source_row_number"],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)


def load_dataset(input_csv: Path, logger: logging.Logger) -> pd.DataFrame:
    """Load the source CSV as a DataFrame without modifying the source file."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    logger.info("Loading combined samples CSV.")
    frame = pd.read_csv(input_csv, low_memory=False)
    frame["_source_row_number"] = np.arange(len(frame), dtype=np.int64)

    required_columns = ["trace_id", "phase", "elapsed_time_s", "sample_index"] + MODELING_CHANNELS
    require_columns(frame, required_columns)

    if frame["trace_id"].isna().any() or frame["trace_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Column 'trace_id' contains missing or blank values; windowing requires a valid trace_id.")

    return frame


def build_metadata_lookup(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Collect file-level metadata once so manifest rows stay consistent."""
    lookup: dict[str, dict[str, Any]] = {}
    sorted_frame = frame.sort_values(by=["trace_id", "_source_row_number"], kind="mergesort")

    for trace_id, file_df in sorted_frame.groupby("trace_id", sort=True, dropna=False):
        file_key = str(trace_id)
        metadata: dict[str, Any] = {"trace_id": file_key}

        for column in PRESERVED_METADATA_COLUMNS:
            if column == "trace_id":
                metadata[column] = file_key
                continue

            if column not in file_df.columns:
                metadata[column] = pd.NA
                continue

            value = first_non_blank(file_df[column])
            if column == "terminated_early":
                value = normalize_optional_bool(value)
            metadata[column] = value

        lookup[file_key] = metadata

    return lookup


def filter_active_rows(frame: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """Keep active-phase rows only and coerce numeric columns used downstream."""
    phase_series = frame["phase"].astype(str).str.strip().str.lower()
    active_df = frame.loc[phase_series.eq("active")].copy()

    if active_df.empty:
        raise ValueError("No active-phase rows found in the input dataset.")

    numeric_columns = ["elapsed_time_s", "sample_index"] + MODELING_CHANNELS
    for column in numeric_columns:
        active_df[column] = pd.to_numeric(active_df[column], errors="coerce")

    active_df = sort_frame(active_df)
    logger.info("Retained %s active rows across %s files.", f"{len(active_df):,}", active_df["trace_id"].nunique())
    return active_df


def infer_sampling_parameters(active_df: pd.DataFrame, logger: logging.Logger) -> tuple[float, float, int, int, int]:
    """
    Infer the dataset-wide sampling interval and derive window parameters.

    The sampling interval is inferred from active rows using the median positive
    difference of elapsed time within each file.
    """
    valid_elapsed_df = active_df.loc[active_df["elapsed_time_s"].notna()].copy()
    invalid_elapsed_rows = int(active_df["elapsed_time_s"].isna().sum())
    if invalid_elapsed_rows:
        logger.warning(
            "Found %s active rows with non-numeric elapsed_time_s; they will be excluded from windowing.",
            f"{invalid_elapsed_rows:,}",
        )

    positive_diffs: list[np.ndarray] = []
    for _, file_df in valid_elapsed_df.groupby("trace_id", sort=True):
        elapsed_values = file_df["elapsed_time_s"].to_numpy(dtype=np.float64)
        if elapsed_values.size < 2:
            continue
        diffs = np.diff(elapsed_values)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            positive_diffs.append(diffs)

    if not positive_diffs:
        raise ValueError("Could not infer a valid sampling interval from active rows.")

    all_diffs = np.concatenate(positive_diffs)
    median_dt = float(np.median(all_diffs))
    if not np.isfinite(median_dt) or median_dt <= 0:
        raise ValueError(f"Inferred invalid median dt: {median_dt}")

    sampling_rate_hz = float(1.0 / median_dt)
    window_len_samples = max(1, int(round(WINDOW_LENGTH_S / median_dt)))
    stride_samples = max(1, int(round(window_len_samples * (1.0 - WINDOW_OVERLAP))))

    logger.info("Inferred median dt: %.6f s", median_dt)
    logger.info("Inferred sampling rate: %.6f Hz", sampling_rate_hz)
    logger.info("Window length: %.2f s -> %s samples", WINDOW_LENGTH_S, f"{window_len_samples:,}")
    logger.info("Stride (50%% overlap): %s samples", f"{stride_samples:,}")

    return median_dt, sampling_rate_hz, window_len_samples, stride_samples, invalid_elapsed_rows


def drop_rows_with_missing_channels(
    active_df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, int, dict[str, int], int]:
    """Drop active rows with missing modeling signals and rows missing elapsed_time_s."""
    missing_channel_mask = active_df[MODELING_CHANNELS].isna().any(axis=1)
    rows_dropped_for_channels = int(missing_channel_mask.sum())

    drops_per_file = (
        active_df.loc[missing_channel_mask]
        .groupby("trace_id", sort=True)
        .size()
        .astype(int)
        .to_dict()
    )

    if rows_dropped_for_channels:
        logger.info(
            "Dropping %s active rows with NaN in at least one selected modeling channel.",
            f"{rows_dropped_for_channels:,}",
        )
        for trace_id in sorted(drops_per_file):
            logger.info("Rows dropped for file %s: %s", trace_id, f"{drops_per_file[trace_id]:,}")

    invalid_elapsed_mask = active_df["elapsed_time_s"].isna()
    invalid_elapsed_drops = int(invalid_elapsed_mask.sum())
    if invalid_elapsed_drops:
        logger.info(
            "Dropping %s additional active rows with missing elapsed_time_s because windowing requires elapsed time.",
            f"{invalid_elapsed_drops:,}",
        )

    cleaned_df = active_df.loc[~missing_channel_mask & ~invalid_elapsed_mask].copy()
    cleaned_df = sort_frame(cleaned_df)
    logger.info("Rows remaining for window construction: %s", f"{len(cleaned_df):,}")
    return cleaned_df, rows_dropped_for_channels, drops_per_file, invalid_elapsed_drops


def get_feature_columns() -> list[str]:
    """Return the deterministic column order for the tabular feature dataset."""
    columns = ["window_dataset_index"]
    for channel in MODELING_CHANNELS:
        for feature_name in CHANNEL_FEATURES:
            columns.append(f"{channel}__{feature_name}")
    columns.extend(RATIO_FEATURES)
    return columns


def get_manifest_columns() -> list[str]:
    """Return the deterministic column order for the window manifest."""
    return ["window_dataset_index"] + PRESERVED_METADATA_COLUMNS + WINDOW_POSITION_COLUMNS


def calculate_slope(values: np.ndarray, x_axis: np.ndarray) -> float:
    """Compute a stable linear slope using covariance/variance form."""
    if values.size < 2:
        return 0.0

    x = np.asarray(x_axis, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if x.size != y.size or not np.isfinite(x).all():
        x = np.arange(y.size, dtype=np.float64)

    x_centered = x - x.mean()
    denominator = float(np.sum(x_centered * x_centered))
    if denominator <= 0.0:
        return 0.0

    y_centered = y - y.mean()
    return float(np.sum(x_centered * y_centered) / denominator)


def compute_channel_feature_block(channel_name: str, values: np.ndarray, x_axis: np.ndarray) -> dict[str, float]:
    """Compute all required engineered features for a single channel window."""
    p10, p25, p75, p90 = np.percentile(values, [10, 25, 75, 90])
    diffs = np.diff(values)

    return {
        f"{channel_name}__mean": float(np.mean(values)),
        f"{channel_name}__std": float(np.std(values, ddof=0)),
        f"{channel_name}__min": float(np.min(values)),
        f"{channel_name}__max": float(np.max(values)),
        f"{channel_name}__median": float(np.median(values)),
        f"{channel_name}__p10": float(p10),
        f"{channel_name}__p90": float(p90),
        f"{channel_name}__iqr": float(p75 - p25),
        f"{channel_name}__slope": calculate_slope(values, x_axis),
        f"{channel_name}__last_minus_first": float(values[-1] - values[0]),
        f"{channel_name}__mean_abs_diff": float(np.mean(np.abs(diffs))) if diffs.size else 0.0,
    }


def compute_ratio_features(window_array: np.ndarray) -> dict[str, float]:
    """Compute safe ratio features relative to package power."""
    pkg = window_array[:, MODELING_CHANNELS.index("power_pkg_W")]
    safe_pkg = np.where(np.abs(pkg) < RATIO_EPSILON, RATIO_EPSILON, pkg)

    core_ratio = window_array[:, MODELING_CHANNELS.index("power_core_W")] / safe_pkg
    uncore_ratio = window_array[:, MODELING_CHANNELS.index("power_uncore_W")] / safe_pkg
    dram_ratio = window_array[:, MODELING_CHANNELS.index("power_dram_W")] / safe_pkg

    return {
        "mean_core_to_pkg_ratio": float(np.mean(core_ratio)),
        "std_core_to_pkg_ratio": float(np.std(core_ratio, ddof=0)),
        "mean_uncore_to_pkg_ratio": float(np.mean(uncore_ratio)),
        "std_uncore_to_pkg_ratio": float(np.std(uncore_ratio, ddof=0)),
        "mean_dram_to_pkg_ratio": float(np.mean(dram_ratio)),
        "std_dram_to_pkg_ratio": float(np.std(dram_ratio, ddof=0)),
    }


def build_window_outputs(
    active_file_ids: list[str],
    cleaned_df: pd.DataFrame,
    metadata_lookup: dict[str, dict[str, Any]],
    window_len_samples: int,
    stride_samples: int,
    logger: logging.Logger,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, list[str]]:
    """Build raw windows, engineered features, and the manifest."""
    feature_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    sequence_windows: list[np.ndarray] = []
    skipped_files: list[str] = []

    grouped_clean = {
        str(trace_id): file_df.reset_index(drop=True)
        for trace_id, file_df in cleaned_df.groupby("trace_id", sort=True, dropna=False)
    }

    logger.info("Building windowed samples per file.")
    for trace_id in active_file_ids:
        file_df = grouped_clean.get(trace_id)
        if file_df is None or len(file_df) < window_len_samples:
            skipped_files.append(trace_id)
            available_rows = 0 if file_df is None else int(len(file_df))
            logger.info(
                "Skipping file %s because it is too short after filtering (%s rows, need %s).",
                trace_id,
                f"{available_rows:,}",
                f"{window_len_samples:,}",
            )
            continue

        metadata = dict(metadata_lookup.get(trace_id, {"trace_id": trace_id}))
        window_count_for_file = 0

        for start_row in range(0, len(file_df) - window_len_samples + 1, stride_samples):
            end_row_exclusive = start_row + window_len_samples
            window_df = file_df.iloc[start_row:end_row_exclusive].copy()
            window_array = window_df[MODELING_CHANNELS].to_numpy(dtype=np.float64, copy=True)

            elapsed = window_df["elapsed_time_s"].to_numpy(dtype=np.float64, copy=True)
            elapsed_x = elapsed - elapsed[0]
            if not np.isfinite(elapsed_x).all() or np.ptp(elapsed_x) <= 0:
                elapsed_x = np.arange(window_array.shape[0], dtype=np.float64)

            window_dataset_index = len(sequence_windows)
            window_index_within_file = window_count_for_file
            window_id = f"{trace_id}_w{window_index_within_file:05d}"

            feature_row: dict[str, Any] = {"window_dataset_index": window_dataset_index}
            for channel_position, channel_name in enumerate(MODELING_CHANNELS):
                feature_row.update(
                    compute_channel_feature_block(channel_name, window_array[:, channel_position], elapsed_x)
                )
            feature_row.update(compute_ratio_features(window_array))
            feature_rows.append(feature_row)

            manifest_row: dict[str, Any] = {"window_dataset_index": window_dataset_index}
            for column in PRESERVED_METADATA_COLUMNS:
                manifest_row[column] = metadata.get(column, pd.NA)

            # Row positions are zero-based positions within the cleaned, active rows
            # for the corresponding file after numeric filtering.
            manifest_row.update(
                {
                    "window_id": window_id,
                    "window_index_within_file": int(window_index_within_file),
                    "window_start_row": int(start_row),
                    "window_end_row": int(end_row_exclusive - 1),
                    "window_start_elapsed_s": float(elapsed[0]),
                    "window_end_elapsed_s": float(elapsed[-1]),
                    "n_samples_in_window": int(window_len_samples),
                    "window_duration_s": float(elapsed[-1] - elapsed[0]),
                }
            )
            manifest_rows.append(manifest_row)

            sequence_windows.append(window_array.astype(np.float32, copy=False))
            window_count_for_file += 1

        logger.info("Built %s windows for file %s.", f"{window_count_for_file:,}", trace_id)

    feature_columns = get_feature_columns()
    manifest_columns = get_manifest_columns()

    if sequence_windows:
        sequence_array = np.stack(sequence_windows, axis=0)
    else:
        sequence_array = np.empty((0, window_len_samples, len(MODELING_CHANNELS)), dtype=np.float32)

    feature_df = pd.DataFrame(feature_rows, columns=feature_columns)
    manifest_df = pd.DataFrame(manifest_rows, columns=manifest_columns)
    return sequence_array, feature_df, manifest_df, skipped_files


def save_outputs(
    output_root: Path,
    sequence_array: np.ndarray,
    feature_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    summary: dict[str, Any],
    logger: logging.Logger,
) -> dict[str, Path]:
    """Write all required output artifacts to disk."""
    output_paths = {
        "sequences": output_root / SEQUENCES_FILENAME,
        "channels": output_root / CHANNEL_NAMES_FILENAME,
        "features": output_root / FEATURES_FILENAME,
        "manifest": output_root / MANIFEST_FILENAME,
        "summary": output_root / SUMMARY_FILENAME,
        "log": output_root / LOG_FILENAME,
    }

    np.savez_compressed(output_paths["sequences"], X=sequence_array)
    logger.info("Saved raw sequence windows: %s", output_paths["sequences"])

    with output_paths["channels"].open("w", encoding="utf-8") as handle:
        json.dump(MODELING_CHANNELS, handle, indent=2)
    logger.info("Saved channel order JSON: %s", output_paths["channels"])

    feature_df.to_csv(output_paths["features"], index=False, encoding="utf-8-sig")
    logger.info("Saved window feature dataset: %s", output_paths["features"])

    manifest_df.to_csv(output_paths["manifest"], index=False, encoding="utf-8-sig")
    logger.info("Saved window manifest: %s", output_paths["manifest"])

    with output_paths["summary"].open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("Saved build summary JSON: %s", output_paths["summary"])

    return output_paths


def count_by_column(frame: pd.DataFrame, column: str) -> dict[str, int]:
    """Build deterministic count dictionaries for manifest metadata columns."""
    if frame.empty or column not in frame.columns:
        return {}

    counts: dict[str, int] = {}
    normalized = frame[column].map(normalize_category_value)
    for key, count in normalized.value_counts(dropna=False).sort_index().items():
        counts[str(key)] = int(count)
    return counts


def build_summary(
    input_row_count: int,
    active_row_count: int,
    rows_dropped_for_channels: int,
    invalid_elapsed_rows: int,
    files_processed: int,
    median_dt: float,
    sampling_rate_hz: float,
    window_len_samples: int,
    stride_samples: int,
    manifest_df: pd.DataFrame,
    skipped_files: list[str],
    drops_per_file: dict[str, int],
) -> dict[str, Any]:
    """Assemble the required JSON summary."""
    files_with_windows = int(manifest_df["trace_id"].nunique()) if not manifest_df.empty else 0
    total_windows = int(len(manifest_df))

    return {
        "input_row_count": int(input_row_count),
        "active_row_count": int(active_row_count),
        "rows_dropped_due_to_nan_in_selected_channels": int(rows_dropped_for_channels),
        "number_of_files_processed": int(files_processed),
        "number_of_files_that_produced_at_least_one_window": int(files_with_windows),
        "files_skipped_because_too_short": list(skipped_files),
        "number_of_files_skipped_because_too_short": int(len(skipped_files)),
        "inferred_median_dt_s": float(median_dt),
        "inferred_sampling_rate_hz": float(sampling_rate_hz),
        "window_length_s": float(WINDOW_LENGTH_S),
        "window_length_samples": int(window_len_samples),
        "stride_samples": int(stride_samples),
        "total_number_of_windows": int(total_windows),
        "window_counts_by_dataset_branch": count_by_column(manifest_df, "dataset_branch"),
        "window_counts_by_workload": count_by_column(manifest_df, "workload"),
        "window_counts_by_task_type": count_by_column(manifest_df, "task_type"),
        "window_counts_by_resolution": count_by_column(manifest_df, "resolution"),
        "window_counts_by_terminated_early": count_by_column(manifest_df, "terminated_early"),
        "rows_dropped_due_to_nan_per_file": {str(key): int(value) for key, value in sorted(drops_per_file.items())},
        "rows_dropped_due_to_invalid_elapsed_s": int(invalid_elapsed_rows),
    }


def print_completion_summary(output_paths: dict[str, Path], total_windows: int, files_with_windows: int) -> None:
    """Print a concise, human-readable completion message."""
    print()
    print("Window dataset build complete.")
    print(f"Total windows: {total_windows:,}")
    print(f"Files with windows: {files_with_windows:,}")
    print(f"Raw sequences: {output_paths['sequences']}")
    print(f"Channel names: {output_paths['channels']}")
    print(f"Features CSV: {output_paths['features']}")
    print(f"Manifest CSV: {output_paths['manifest']}")
    print(f"Summary JSON: {output_paths['summary']}")
    print(f"Log file: {output_paths['log']}")


def main() -> None:
    """Run the full window-dataset build pipeline."""
    input_csv = Path(INPUT_CSV)
    output_root = Path(OUTPUT_ROOT)
    logger = setup_logger(output_root, input_csv)

    try:
        raw_df = load_dataset(input_csv, logger)
        metadata_lookup = build_metadata_lookup(raw_df)

        active_df = filter_active_rows(raw_df, logger)
        active_file_ids = sorted(active_df["trace_id"].astype(str).unique().tolist())

        median_dt, sampling_rate_hz, window_len_samples, stride_samples, invalid_elapsed_rows = (
            infer_sampling_parameters(active_df, logger)
        )

        cleaned_df, rows_dropped_for_channels, drops_per_file, invalid_elapsed_drops = (
            drop_rows_with_missing_channels(active_df, logger)
        )

        if invalid_elapsed_drops != invalid_elapsed_rows:
            logger.warning(
                "Mismatch between elapsed_time_s drop counts observed during inference (%s) and cleaning (%s).",
                invalid_elapsed_rows,
                invalid_elapsed_drops,
            )

        sequence_array, feature_df, manifest_df, skipped_files = build_window_outputs(
            active_file_ids=active_file_ids,
            cleaned_df=cleaned_df,
            metadata_lookup=metadata_lookup,
            window_len_samples=window_len_samples,
            stride_samples=stride_samples,
            logger=logger,
        )

        summary = build_summary(
            input_row_count=len(raw_df),
            active_row_count=len(active_df),
            rows_dropped_for_channels=rows_dropped_for_channels,
            invalid_elapsed_rows=invalid_elapsed_drops,
            files_processed=len(active_file_ids),
            median_dt=median_dt,
            sampling_rate_hz=sampling_rate_hz,
            window_len_samples=window_len_samples,
            stride_samples=stride_samples,
            manifest_df=manifest_df,
            skipped_files=skipped_files,
            drops_per_file=drops_per_file,
        )

        output_paths = save_outputs(
            output_root=output_root,
            sequence_array=sequence_array,
            feature_df=feature_df,
            manifest_df=manifest_df,
            summary=summary,
            logger=logger,
        )

        logger.info("Window build finished successfully.")
        logger.info("Total windows built: %s", f"{len(manifest_df):,}")
        logger.info(
            "Files with at least one window: %s / %s",
            f"{summary['number_of_files_that_produced_at_least_one_window']:,}",
            f"{summary['number_of_files_processed']:,}",
        )

        print_completion_summary(
            output_paths=output_paths,
            total_windows=int(summary["total_number_of_windows"]),
            files_with_windows=int(summary["number_of_files_that_produced_at_least_one_window"]),
        )
    except Exception:
        logger.exception("Window dataset build failed.")
        raise


if __name__ == "__main__":
    main()
