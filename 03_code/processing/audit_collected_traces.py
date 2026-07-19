#!/usr/bin/env python3
"""
Audit thesis dataset CSV files and generate file-level inventory outputs.

Outputs are written under the Generated root:
- manifests/dataset_manifest.csv
- audit/dataset_audit_report.csv
- audit/bad_files.csv
- logs/audit_summary.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dataset_utils import (
    BLANK_METADATA_ERROR_FIELDS,
    BLANK_METADATA_WARNING_FIELDS,
    BRANCH_ALL,
    CONSTANT_METADATA_COLUMNS,
    DEFAULT_DATA_ROOT,
    DEFAULT_GENERATED_ROOT,
    DELTA_COLUMNS,
    EXPECTED_COLUMNS,
    POWER_COLUMNS,
    detect_utf8_bom,
    discover_csv_files,
    ensure_columns,
    ensure_generated_structure,
    file_sha1,
    first_non_blank,
    join_values,
    load_csv,
    log,
    normalize_value,
    normalized_unique_values,
    numeric_series,
    relative_data_path,
    read_header,
    require_dependencies,
    safe_float,
    save_dataframe,
    series_first,
    series_last,
    series_mean,
    stable_file_id,
    write_json,
)

try:  # pragma: no cover - import availability depends on the environment
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]


MANIFEST_COLUMNS = [
    "dataset_branch",
    "file_id",
    "file_hash_sha1",
    "file_path",
    "relative_path",
    "file_name",
    "folder_name",
    "row_count",
    "duration_s",
    "duration_from_timestamps_s",
    "start_timestamp",
    "end_timestamp",
    "median_dt_s",
    "mean_dt_s",
    "estimated_sampling_rate_hz",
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
    "phase_values",
    "status_values",
    "energy_pkg_start",
    "energy_pkg_end",
    "mean_power_pkg_W",
    "mean_power_core_W",
    "mean_power_uncore_W",
    "mean_power_dram_W",
    "cpu_util_mean",
    "cpu_freq_mean",
    "cpu_temp_mean",
    "mem_percent_mean",
]


AUDIT_COLUMNS = [
    "dataset_branch",
    "file_id",
    "file_hash_sha1",
    "file_path",
    "relative_path",
    "file_name",
    "folder_name",
    "file_readable",
    "non_empty_file",
    "file_size_bytes",
    "utf8_bom_detected",
    "header_issue_detected",
    "duplicate_columns",
    "missing_columns",
    "extra_columns",
    "blank_header_columns",
    "expected_columns_ok",
    "row_count",
    "duration_s",
    "duration_from_timestamps_s",
    "duration_mismatch_s",
    "start_timestamp",
    "end_timestamp",
    "timestamp_parseable",
    "timestamp_parse_rate",
    "elapsed_s_monotonic_increasing",
    "sample_index_monotonic_increasing",
    "sample_index_unique",
    "median_dt_s",
    "mean_dt_s",
    "estimated_sampling_rate_hz",
    "median_dt_reasonable",
    "metadata_constant_ok",
    "non_constant_metadata_fields",
    "blank_metadata_fields",
    "later_nan_fields",
    "later_nan_count",
    "negative_power_fields",
    "negative_power_count",
    "negative_delta_energy_fields",
    "negative_delta_energy_count",
    "suspiciously_short",
    "suspiciously_low_row_count",
    "duplicate_run_id_count",
    "duplicate_file_hash_count",
    "phase_values",
    "status_values",
    "schema_ok",
    "time_ok",
    "metadata_ok",
    "values_ok",
    "overall_pass",
    "error_count",
    "warning_count",
    "issue_count",
    "issue_types",
    "issue_messages",
    "error_messages",
    "warning_messages",
]

ALLOWED_BLANK_METADATA_BY_BRANCH = {
    "ffmpeg": {"output_mode"},
    "manual": set(),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Audit thesis dataset CSV files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Raw dataset root (default: {DEFAULT_DATA_ROOT})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_GENERATED_ROOT,
        help=f"Generated output root (default: {DEFAULT_GENERATED_ROOT})",
    )
    parser.add_argument(
        "--branch",
        choices=[BRANCH_ALL, "ffmpeg", "manual"],
        default=BRANCH_ALL,
        help="Dataset branch to audit.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with a non-zero status if any audited file has an ERROR.",
    )
    return parser.parse_args()


def threshold_for_branch(branch: str) -> dict[str, float]:
    """Return lightweight audit thresholds for each branch."""
    if branch == "ffmpeg":
        return {"short_duration_s": 3.0, "low_row_count": 20.0}
    return {"short_duration_s": 15.0, "low_row_count": 100.0}


def make_empty_manifest(branch: str, file_path: Path, raw_root: Path) -> dict[str, Any]:
    """Create a default manifest row."""
    relative_path = relative_data_path(file_path, raw_root)
    return {
        "dataset_branch": branch,
        "file_id": stable_file_id(relative_path),
        "file_hash_sha1": "",
        "file_path": str(file_path),
        "relative_path": relative_path,
        "file_name": file_path.name,
        "folder_name": file_path.parent.name,
        "row_count": 0,
        "duration_s": None,
        "duration_from_timestamps_s": None,
        "start_timestamp": "",
        "end_timestamp": "",
        "median_dt_s": None,
        "mean_dt_s": None,
        "estimated_sampling_rate_hz": None,
        "run_id": "",
        "workload": "",
        "source_id": "",
        "source_dataset": "",
        "app_name": "",
        "task_type": "",
        "is_video_workload": "",
        "input_codec": "",
        "output_codec": "",
        "resolution": "",
        "output_mode": "",
        "ffmpeg_stream_loop": "",
        "run_limit_mode": "",
        "terminated_early": "",
        "phase_values": "",
        "status_values": "",
        "energy_pkg_start": None,
        "energy_pkg_end": None,
        "mean_power_pkg_W": None,
        "mean_power_core_W": None,
        "mean_power_uncore_W": None,
        "mean_power_dram_W": None,
        "cpu_util_mean": None,
        "cpu_freq_mean": None,
        "cpu_temp_mean": None,
        "mem_percent_mean": None,
    }


def make_empty_audit(branch: str, file_path: Path, raw_root: Path) -> dict[str, Any]:
    """Create a default audit row."""
    relative_path = relative_data_path(file_path, raw_root)
    return {
        "dataset_branch": branch,
        "file_id": stable_file_id(relative_path),
        "file_hash_sha1": "",
        "file_path": str(file_path),
        "relative_path": relative_path,
        "file_name": file_path.name,
        "folder_name": file_path.parent.name,
        "file_readable": False,
        "non_empty_file": False,
        "file_size_bytes": 0,
        "utf8_bom_detected": False,
        "header_issue_detected": False,
        "duplicate_columns": "",
        "missing_columns": "",
        "extra_columns": "",
        "blank_header_columns": "",
        "expected_columns_ok": False,
        "row_count": 0,
        "duration_s": None,
        "duration_from_timestamps_s": None,
        "duration_mismatch_s": None,
        "start_timestamp": "",
        "end_timestamp": "",
        "timestamp_parseable": False,
        "timestamp_parse_rate": 0.0,
        "elapsed_s_monotonic_increasing": False,
        "sample_index_monotonic_increasing": False,
        "sample_index_unique": False,
        "median_dt_s": None,
        "mean_dt_s": None,
        "estimated_sampling_rate_hz": None,
        "median_dt_reasonable": False,
        "metadata_constant_ok": False,
        "non_constant_metadata_fields": "",
        "blank_metadata_fields": "",
        "later_nan_fields": "",
        "later_nan_count": 0,
        "negative_power_fields": "",
        "negative_power_count": 0,
        "negative_delta_energy_fields": "",
        "negative_delta_energy_count": 0,
        "suspiciously_short": False,
        "suspiciously_low_row_count": False,
        "duplicate_run_id_count": 0,
        "duplicate_file_hash_count": 0,
        "phase_values": "",
        "status_values": "",
        "schema_ok": False,
        "time_ok": False,
        "metadata_ok": False,
        "values_ok": False,
        "overall_pass": False,
        "error_count": 0,
        "warning_count": 0,
        "issue_count": 0,
        "issue_types": "",
        "issue_messages": "",
        "error_messages": "",
        "warning_messages": "",
        "_issues": [],
    }


def add_issue(
    audit_row: dict[str, Any],
    severity: str,
    code: str,
    group: str,
    message: str,
) -> None:
    """Append a structured issue to an audit row."""
    audit_row["_issues"].append(
        {"severity": severity, "code": code, "group": group, "message": message}
    )


def safe_series(df: "pd.DataFrame", column: str) -> "pd.Series":
    """Return a column as a Series, or an empty placeholder if missing."""
    if column not in df.columns:
        return pd.Series(dtype="object")
    return df[column]


def summarize_metadata(df: "pd.DataFrame", manifest_row: dict[str, Any]) -> None:
    """Populate manifest metadata values from the current file."""
    for column in CONSTANT_METADATA_COLUMNS:
        manifest_row[column] = first_non_blank(safe_series(df, column))

    manifest_row["phase_values"] = join_values(normalized_unique_values(safe_series(df, "phase")))
    manifest_row["status_values"] = join_values(normalized_unique_values(safe_series(df, "status")))
    manifest_row["energy_pkg_start"] = series_first(safe_series(df, "energy_pkg_J"))
    manifest_row["energy_pkg_end"] = series_last(safe_series(df, "energy_pkg_J"))
    manifest_row["mean_power_pkg_W"] = series_mean(safe_series(df, "power_pkg_W"))
    manifest_row["mean_power_core_W"] = series_mean(safe_series(df, "power_core_W"))
    manifest_row["mean_power_uncore_W"] = series_mean(safe_series(df, "power_uncore_W"))
    manifest_row["mean_power_dram_W"] = series_mean(safe_series(df, "power_dram_W"))
    manifest_row["cpu_util_mean"] = series_mean(safe_series(df, "cpu_util_pct"))
    manifest_row["cpu_freq_mean"] = series_mean(safe_series(df, "cpu_freq_MHz"))
    manifest_row["cpu_temp_mean"] = series_mean(safe_series(df, "cpu_temp_C"))
    manifest_row["mem_percent_mean"] = series_mean(safe_series(df, "mem_percent"))


def evaluate_time_columns(
    df: "pd.DataFrame",
    branch: str,
    manifest_row: dict[str, Any],
    audit_row: dict[str, Any],
) -> None:
    """Evaluate timestamps, elapsed time, and sampling intervals."""
    thresholds = threshold_for_branch(branch)

    timestamp_series = pd.to_datetime(safe_series(df, "timestamp_iso"), errors="coerce")
    elapsed_series = numeric_series(safe_series(df, "elapsed_s"))
    sample_index_series = numeric_series(safe_series(df, "sample_index"))

    timestamp_parse_rate = float(timestamp_series.notna().mean()) if len(df) else 0.0
    audit_row["timestamp_parse_rate"] = timestamp_parse_rate
    audit_row["timestamp_parseable"] = bool(timestamp_parse_rate == 1.0 and len(df) > 0)

    if len(df) == 0:
        add_issue(audit_row, "ERROR", "empty_data_rows", "schema", "The CSV contains no sample rows.")
        return

    if timestamp_parse_rate == 0.0:
        add_issue(
            audit_row,
            "ERROR",
            "timestamp_parse_failed",
            "time",
            "No timestamp_iso values could be parsed.",
        )
    elif timestamp_parse_rate < 1.0:
        add_issue(
            audit_row,
            "WARNING",
            "timestamp_parse_partial",
            "time",
            f"Only {timestamp_parse_rate:.1%} of timestamp_iso values were parseable.",
        )

    valid_timestamps = timestamp_series.dropna()
    if not valid_timestamps.empty:
        manifest_row["start_timestamp"] = valid_timestamps.iloc[0].isoformat()
        manifest_row["end_timestamp"] = valid_timestamps.iloc[-1].isoformat()
        audit_row["start_timestamp"] = manifest_row["start_timestamp"]
        audit_row["end_timestamp"] = manifest_row["end_timestamp"]

    elapsed_valid = elapsed_series.dropna()
    sample_valid = sample_index_series.dropna()

    if len(elapsed_valid) < len(df):
        add_issue(
            audit_row,
            "WARNING",
            "elapsed_missing_values",
            "time",
            "elapsed_s contains missing or non-numeric values.",
        )

    if len(sample_valid) < len(df):
        add_issue(
            audit_row,
            "WARNING",
            "sample_index_missing_values",
            "time",
            "sample_index contains missing or non-numeric values.",
        )

    elapsed_diff = elapsed_valid.diff().dropna()
    sample_index_diff = sample_valid.diff().dropna()

    elapsed_monotonic = bool(elapsed_diff.gt(0).all()) if not elapsed_diff.empty else len(elapsed_valid) <= 1
    sample_index_monotonic = (
        bool(sample_index_diff.gt(0).all()) if not sample_index_diff.empty else len(sample_valid) <= 1
    )
    sample_unique = bool(sample_valid.is_unique) if not sample_valid.empty else len(df) <= 1

    audit_row["elapsed_s_monotonic_increasing"] = elapsed_monotonic
    audit_row["sample_index_monotonic_increasing"] = sample_index_monotonic
    audit_row["sample_index_unique"] = sample_unique

    if not elapsed_monotonic:
        add_issue(
            audit_row,
            "ERROR",
            "elapsed_not_monotonic",
            "time",
            "elapsed_s is not strictly increasing.",
        )

    if not sample_index_monotonic:
        add_issue(
            audit_row,
            "ERROR",
            "sample_index_not_monotonic",
            "time",
            "sample_index is not strictly increasing.",
        )

    if not sample_unique:
        add_issue(
            audit_row,
            "ERROR",
            "sample_index_not_unique",
            "time",
            "sample_index contains duplicate values.",
        )

    positive_dt = elapsed_diff[elapsed_diff > 0]
    median_dt = safe_float(positive_dt.median()) if not positive_dt.empty else None
    mean_dt = safe_float(positive_dt.mean()) if not positive_dt.empty else None
    estimated_sampling_rate_hz = None
    if median_dt is not None and median_dt > 0:
        estimated_sampling_rate_hz = 1.0 / median_dt

    manifest_row["median_dt_s"] = median_dt
    manifest_row["mean_dt_s"] = mean_dt
    manifest_row["estimated_sampling_rate_hz"] = estimated_sampling_rate_hz
    audit_row["median_dt_s"] = median_dt
    audit_row["mean_dt_s"] = mean_dt
    audit_row["estimated_sampling_rate_hz"] = estimated_sampling_rate_hz

    if len(df) > 1 and median_dt is None:
        add_issue(
            audit_row,
            "ERROR",
            "sampling_interval_missing",
            "time",
            "Sampling interval could not be estimated from elapsed_s.",
        )
    elif median_dt is not None and (median_dt < 0.03 or median_dt > 0.5):
        add_issue(
            audit_row,
            "WARNING",
            "sampling_interval_unusual",
            "time",
            f"median_dt_s={median_dt:.6f} is outside the expected ~10 Hz range.",
        )

    audit_row["median_dt_reasonable"] = bool(median_dt is not None and 0.03 <= median_dt <= 0.5)

    duration_s = None
    if len(elapsed_valid) >= 2:
        duration_s = safe_float(elapsed_valid.iloc[-1] - elapsed_valid.iloc[0])
    manifest_row["duration_s"] = duration_s
    audit_row["duration_s"] = duration_s

    duration_from_timestamps_s = None
    if len(valid_timestamps) >= 2:
        duration_from_timestamps_s = safe_float(
            (valid_timestamps.iloc[-1] - valid_timestamps.iloc[0]).total_seconds()
        )
    manifest_row["duration_from_timestamps_s"] = duration_from_timestamps_s
    audit_row["duration_from_timestamps_s"] = duration_from_timestamps_s

    if duration_s is not None and duration_s < thresholds["short_duration_s"]:
        audit_row["suspiciously_short"] = True
        add_issue(
            audit_row,
            "WARNING",
            "short_duration",
            "time",
            f"duration_s={duration_s:.3f} is shorter than the branch threshold.",
        )

    if len(df) < thresholds["low_row_count"]:
        audit_row["suspiciously_low_row_count"] = True
        add_issue(
            audit_row,
            "WARNING",
            "low_row_count",
            "time",
            f"row_count={len(df)} is lower than the branch threshold.",
        )

    if duration_s is not None and duration_from_timestamps_s is not None:
        duration_mismatch_s = abs(duration_s - duration_from_timestamps_s)
        audit_row["duration_mismatch_s"] = duration_mismatch_s
        major_threshold = max(1.0, 0.10 * max(duration_s, duration_from_timestamps_s, 1.0))
        hard_threshold = max(5.0, 0.25 * max(duration_s, duration_from_timestamps_s, 1.0))
        if duration_mismatch_s > hard_threshold:
            add_issue(
                audit_row,
                "ERROR",
                "duration_mismatch_major",
                "time",
                f"elapsed_s and timestamp_iso durations differ by {duration_mismatch_s:.3f}s.",
            )
        elif duration_mismatch_s > major_threshold:
            add_issue(
                audit_row,
                "WARNING",
                "duration_mismatch_warning",
                "time",
                f"elapsed_s and timestamp_iso durations differ by {duration_mismatch_s:.3f}s.",
            )


def evaluate_schema(
    file_path: Path,
    df: "pd.DataFrame",
    manifest_row: dict[str, Any],
    audit_row: dict[str, Any],
) -> None:
    """Evaluate header/schema quality."""
    raw_header = read_header(file_path)
    header = list(df.columns)
    header_counter = Counter(raw_header if raw_header else header)
    duplicate_columns = sorted([name for name, count in header_counter.items() if count > 1])
    blank_headers = sorted([name for name in (raw_header if raw_header else header) if not normalize_value(name)])
    missing_columns = sorted([column for column in EXPECTED_COLUMNS if column not in header])
    extra_columns = sorted([column for column in header if column not in EXPECTED_COLUMNS])

    audit_row["duplicate_columns"] = join_values(duplicate_columns)
    audit_row["blank_header_columns"] = join_values(blank_headers)
    audit_row["missing_columns"] = join_values(missing_columns)
    audit_row["extra_columns"] = join_values(extra_columns)
    audit_row["expected_columns_ok"] = len(missing_columns) == 0 and len(duplicate_columns) == 0
    # BOM presence is informational only; this flag tracks actual header/schema issues.
    audit_row["header_issue_detected"] = bool(
        duplicate_columns or blank_headers or missing_columns
    )

    if duplicate_columns:
        add_issue(
            audit_row,
            "ERROR",
            "duplicate_columns",
            "schema",
            f"Duplicate column names detected: {join_values(duplicate_columns)}.",
        )
    if blank_headers:
        audit_row["header_issue_detected"] = True
        add_issue(
            audit_row,
            "WARNING",
            "blank_header_name",
            "schema",
            f"Blank header names detected: {join_values(blank_headers)}.",
        )
    if missing_columns:
        add_issue(
            audit_row,
            "ERROR",
            "missing_columns",
            "schema",
            f"Missing expected columns: {join_values(missing_columns)}.",
        )
    if extra_columns:
        add_issue(
            audit_row,
            "WARNING",
            "extra_columns",
            "schema",
            f"Extra columns detected: {join_values(extra_columns)}.",
        )

    manifest_row["row_count"] = int(len(df))
    audit_row["row_count"] = int(len(df))

    if len(df) == 0:
        add_issue(
            audit_row,
            "ERROR",
            "empty_file",
            "schema",
            "The CSV file contains headers but no rows.",
        )

    if not file_path.exists():
        add_issue(
            audit_row,
            "ERROR",
            "file_missing",
            "schema",
            "The file no longer exists.",
        )


def evaluate_metadata(
    df: "pd.DataFrame",
    branch: str,
    manifest_row: dict[str, Any],
    audit_row: dict[str, Any],
) -> None:
    """Evaluate metadata consistency and completeness."""
    non_constant_fields: list[str] = []
    blank_metadata_fields: list[str] = []

    for column in CONSTANT_METADATA_COLUMNS:
        series = safe_series(df, column)
        unique_values = normalized_unique_values(series, drop_blank=True)
        if len(unique_values) > 1:
            non_constant_fields.append(column)
            add_issue(
                audit_row,
                "ERROR",
                f"metadata_not_constant:{column}",
                "metadata",
                f"Metadata field {column} varies within the file: {join_values(unique_values)}.",
            )

        representative_value = manifest_row.get(column, "")
        if not normalize_value(representative_value):
            allowed_blank = column in ALLOWED_BLANK_METADATA_BY_BRANCH.get(branch, set())
            if allowed_blank:
                continue

            blank_metadata_fields.append(column)

            if column in BLANK_METADATA_ERROR_FIELDS:
                severity = "ERROR"
            elif column in BLANK_METADATA_WARNING_FIELDS:
                severity = "WARNING"
            else:
                # Non-critical blanks outside warning list are informational only.
                continue
            add_issue(
                audit_row,
                severity,
                f"blank_metadata:{column}",
                "metadata",
                f"Metadata field {column} is blank or missing for the file.",
            )

    audit_row["non_constant_metadata_fields"] = join_values(non_constant_fields)
    audit_row["blank_metadata_fields"] = join_values(blank_metadata_fields)
    audit_row["metadata_constant_ok"] = len(non_constant_fields) == 0


def evaluate_numeric_values(df: "pd.DataFrame", audit_row: dict[str, Any]) -> None:
    """Evaluate NaNs, negative values, and phase/value summaries."""
    later_nan_fields: list[str] = []
    negative_power_fields: list[str] = []
    negative_delta_fields: list[str] = []
    later_nan_count = 0
    negative_power_count = 0
    negative_delta_count = 0

    for column in DELTA_COLUMNS + POWER_COLUMNS:
        series = numeric_series(safe_series(df, column))
        if len(series) > 1:
            later_nan_total = int(series.iloc[1:].isna().sum())
            later_nan_count += later_nan_total
            if later_nan_total > 0:
                later_nan_fields.append(column)
                ratio = later_nan_total / max(len(series) - 1, 1)
                severity = "ERROR" if ratio > 0.20 else "WARNING"
                add_issue(
                    audit_row,
                    severity,
                    f"later_nan:{column}",
                    "values",
                    f"{column} has {later_nan_total} NaN values after the first row.",
                )

    for column in POWER_COLUMNS:
        series = numeric_series(safe_series(df, column))
        negatives = int(series.lt(0).sum(skipna=True))
        negative_power_count += negatives
        if negatives > 0:
            negative_power_fields.append(column)
            add_issue(
                audit_row,
                "ERROR",
                f"negative_power:{column}",
                "values",
                f"{column} contains {negatives} negative values.",
            )

    for column in DELTA_COLUMNS:
        series = numeric_series(safe_series(df, column))
        negatives = int(series.lt(0).sum(skipna=True))
        negative_delta_count += negatives
        if negatives > 0:
            negative_delta_fields.append(column)
            add_issue(
                audit_row,
                "ERROR",
                f"negative_delta_energy:{column}",
                "values",
                f"{column} contains {negatives} negative values.",
            )

    audit_row["later_nan_fields"] = join_values(later_nan_fields)
    audit_row["later_nan_count"] = later_nan_count
    audit_row["negative_power_fields"] = join_values(negative_power_fields)
    audit_row["negative_power_count"] = negative_power_count
    audit_row["negative_delta_energy_fields"] = join_values(negative_delta_fields)
    audit_row["negative_delta_energy_count"] = negative_delta_count
    audit_row["phase_values"] = join_values(normalized_unique_values(safe_series(df, "phase")))
    audit_row["status_values"] = join_values(normalized_unique_values(safe_series(df, "status")))


def finalize_audit_row(audit_row: dict[str, Any]) -> None:
    """Compute derived pass/fail columns from the structured issues."""
    issues = audit_row.pop("_issues", [])
    errors = [issue for issue in issues if issue["severity"] == "ERROR"]
    warnings = [issue for issue in issues if issue["severity"] == "WARNING"]

    error_groups = {issue["group"] for issue in errors}
    audit_row["schema_ok"] = "schema" not in error_groups
    audit_row["time_ok"] = "time" not in error_groups
    audit_row["metadata_ok"] = "metadata" not in error_groups
    audit_row["values_ok"] = "values" not in error_groups
    audit_row["overall_pass"] = len(errors) == 0

    audit_row["error_count"] = len(errors)
    audit_row["warning_count"] = len(warnings)
    audit_row["issue_count"] = len(issues)
    audit_row["issue_types"] = join_values([issue["code"] for issue in issues])
    audit_row["issue_messages"] = " || ".join(
        f"{issue['severity']}:{issue['code']}:{issue['message']}" for issue in issues
    )
    audit_row["error_messages"] = " || ".join(
        f"{issue['code']}:{issue['message']}" for issue in errors
    )
    audit_row["warning_messages"] = " || ".join(
        f"{issue['code']}:{issue['message']}" for issue in warnings
    )


def audit_single_file(
    branch: str,
    file_path: Path,
    raw_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit one CSV file and return manifest and audit rows."""
    manifest_row = make_empty_manifest(branch, file_path, raw_root)
    audit_row = make_empty_audit(branch, file_path, raw_root)

    try:
        audit_row["file_size_bytes"] = file_path.stat().st_size
        audit_row["non_empty_file"] = audit_row["file_size_bytes"] > 0
        audit_row["utf8_bom_detected"] = detect_utf8_bom(file_path)
        manifest_row["file_hash_sha1"] = file_sha1(file_path)
        audit_row["file_hash_sha1"] = manifest_row["file_hash_sha1"]
    except OSError as exc:
        add_issue(
            audit_row,
            "ERROR",
            "file_unreadable",
            "schema",
            f"Could not access file: {exc}",
        )
        return manifest_row, audit_row

    if audit_row["file_size_bytes"] == 0:
        add_issue(audit_row, "ERROR", "empty_file_bytes", "schema", "The CSV file size is 0 bytes.")
        return manifest_row, audit_row

    try:
        # Preserve literal metadata tokens like "null" as text so they are not
        # auto-converted to NaN by pandas during audit checks.
        df = load_csv(file_path, keep_default_na=False)
        audit_row["file_readable"] = True
    except Exception as exc:  # pragma: no cover - data dependent
        add_issue(
            audit_row,
            "ERROR",
            "csv_parse_error",
            "schema",
            f"pandas could not read the CSV file: {exc}",
        )
        return manifest_row, audit_row

    evaluate_schema(file_path, df, manifest_row, audit_row)
    df = ensure_columns(df, EXPECTED_COLUMNS)
    summarize_metadata(df, manifest_row)
    evaluate_time_columns(df, branch, manifest_row, audit_row)
    evaluate_metadata(df, branch, manifest_row, audit_row)
    evaluate_numeric_values(df, audit_row)

    manifest_row["phase_values"] = audit_row["phase_values"]
    manifest_row["status_values"] = audit_row["status_values"]
    audit_row["non_empty_file"] = bool(len(df) > 0)
    return manifest_row, audit_row


def apply_cross_file_checks(audit_rows: list[dict[str, Any]], manifest_rows: list[dict[str, Any]]) -> None:
    """Apply duplicate run ID and duplicate file-hash checks after the scan."""
    run_id_to_indexes: dict[str, list[int]] = defaultdict(list)
    hash_to_indexes: dict[str, list[int]] = defaultdict(list)

    for index, manifest_row in enumerate(manifest_rows):
        run_id = normalize_value(manifest_row.get("run_id"))
        file_hash = normalize_value(manifest_row.get("file_hash_sha1"))
        if run_id:
            run_id_to_indexes[run_id].append(index)
        if file_hash:
            hash_to_indexes[file_hash].append(index)

    for run_id, indexes in run_id_to_indexes.items():
        if len(indexes) <= 1:
            continue
        for index in indexes:
            audit_rows[index]["duplicate_run_id_count"] = len(indexes)
            audit_rows[index]["_issues"].append(
                {
                    "severity": "WARNING",
                    "code": "duplicate_run_id_across_files",
                    "group": "metadata",
                    "message": f"run_id {run_id} appears in {len(indexes)} files.",
                }
            )

    for file_hash, indexes in hash_to_indexes.items():
        if len(indexes) <= 1:
            continue
        for index in indexes:
            audit_rows[index]["duplicate_file_hash_count"] = len(indexes)
            audit_rows[index]["_issues"].append(
                {
                    "severity": "WARNING",
                    "code": "duplicate_file_content",
                    "group": "values",
                    "message": f"file_hash_sha1 {file_hash} appears in {len(indexes)} files.",
                }
            )

    for audit_row in audit_rows:
        finalize_audit_row(audit_row)


def build_summary(
    manifest_df: "pd.DataFrame",
    audit_df: "pd.DataFrame",
    selected_branch: str,
    raw_root: Path,
    generated_root: Path,
) -> dict[str, Any]:
    """Build the aggregate JSON summary for the audit run."""
    branch_counts = (
        manifest_df.groupby("dataset_branch").size().to_dict() if not manifest_df.empty else {}
    )

    overall = {
        "selected_branch": selected_branch,
        "raw_root": str(raw_root),
        "generated_root": str(generated_root),
        "file_count": int(len(manifest_df)),
        "pass_count": int(audit_df["overall_pass"].sum()) if not audit_df.empty else 0,
        "fail_count": int((~audit_df["overall_pass"]).sum()) if not audit_df.empty else 0,
        "warning_file_count": int((audit_df["warning_count"] > 0).sum()) if not audit_df.empty else 0,
        "error_file_count": int((audit_df["error_count"] > 0).sum()) if not audit_df.empty else 0,
        "branch_counts": {key: int(value) for key, value in branch_counts.items()},
        "total_rows": int(pd.to_numeric(manifest_df["row_count"], errors="coerce").fillna(0).sum())
        if not manifest_df.empty
        else 0,
        "total_duration_s": safe_float(
            pd.to_numeric(manifest_df["duration_s"], errors="coerce").fillna(0).sum()
        )
        if not manifest_df.empty
        else 0.0,
    }

    issue_counter = Counter()
    blank_metadata_counter = Counter()
    for _, row in audit_df.iterrows():
        for code in str(row.get("issue_types", "")).split("|"):
            token = code.strip()
            if token:
                issue_counter[token] += 1
        for field in str(row.get("blank_metadata_fields", "")).split("|"):
            token = field.strip()
            if token:
                blank_metadata_counter[token] += 1

    duplicate_run_id_files = int((audit_df["duplicate_run_id_count"] > 0).sum()) if not audit_df.empty else 0
    duplicate_hash_files = (
        int((audit_df["duplicate_file_hash_count"] > 0).sum()) if not audit_df.empty else 0
    )

    return {
        "summary": overall,
        "issue_type_counts": dict(issue_counter.most_common()),
        "blank_metadata_field_counts": dict(blank_metadata_counter.most_common()),
        "duplicate_run_id_file_count": duplicate_run_id_files,
        "duplicate_file_hash_file_count": duplicate_hash_files,
    }


def main() -> None:
    """Entry point."""
    args = parse_args()
    require_dependencies("pandas")

    paths = ensure_generated_structure(args.out)
    raw_root = args.root

    if not raw_root.exists():
        raise SystemExit(f"Raw dataset root does not exist: {raw_root}")

    csv_files = discover_csv_files(raw_root, args.branch)
    log(f"Auditing {len(csv_files)} CSV file(s) from branch selection '{args.branch}'.")

    manifest_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for index, (branch, file_path) in enumerate(csv_files, start=1):
        log(f"[{index}/{len(csv_files)}] Auditing {relative_data_path(file_path, raw_root)}")
        manifest_row, audit_row = audit_single_file(branch, file_path, raw_root)
        manifest_rows.append(manifest_row)
        audit_rows.append(audit_row)

    apply_cross_file_checks(audit_rows, manifest_rows)

    manifest_df = pd.DataFrame(manifest_rows).reindex(columns=MANIFEST_COLUMNS)
    audit_df = pd.DataFrame(audit_rows).reindex(columns=AUDIT_COLUMNS)
    bad_files_df = audit_df.loc[audit_df["issue_count"] > 0].copy()

    manifest_path = paths["manifests"] / "dataset_manifest.csv"
    audit_path = paths["audit"] / "dataset_audit_report.csv"
    bad_files_path = paths["audit"] / "bad_files.csv"
    summary_path = paths["logs"] / "audit_summary.json"

    save_dataframe(manifest_df, manifest_path)
    save_dataframe(audit_df, audit_path)
    save_dataframe(bad_files_df, bad_files_path)
    write_json(build_summary(manifest_df, audit_df, args.branch, raw_root, args.out), summary_path)

    pass_count = int(audit_df["overall_pass"].sum()) if not audit_df.empty else 0
    fail_count = int((~audit_df["overall_pass"]).sum()) if not audit_df.empty else 0
    warning_files = int((audit_df["warning_count"] > 0).sum()) if not audit_df.empty else 0

    log(f"Saved manifest: {manifest_path}")
    log(f"Saved audit report: {audit_path}")
    log(f"Saved bad-file review list: {bad_files_path}")
    log(f"Saved audit summary JSON: {summary_path}")
    log(
        "Audit summary: "
        f"files={len(audit_df)}, passed={pass_count}, failed={fail_count}, warning_files={warning_files}"
    )

    if args.fail_on_error and fail_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
