#!/usr/bin/env python3
"""
Combine audited thesis dataset CSV files into analysis-ready outputs.

Inputs:
- Generated/manifests/dataset_manifest.csv
- Generated/audit/dataset_audit_report.csv

Outputs:
- Generated/combined/all_samples.csv
- Generated/combined/ffmpeg_samples.csv
- Generated/combined/manual_samples.csv
- Generated/combined/run_level_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dataset_utils import (
    BRANCH_ALL,
    DEFAULT_DATA_ROOT,
    DEFAULT_GENERATED_ROOT,
    EXPECTED_COLUMNS,
    ensure_columns,
    ensure_generated_structure,
    first_non_blank,
    join_values,
    load_csv,
    log,
    normalize_value,
    numeric_series,
    parse_bool_arg,
    read_header,
    require_dependencies,
    save_dataframe,
    series_mean,
    series_std,
)

try:  # pragma: no cover - import availability depends on the environment
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]


RUN_SUMMARY_COLUMNS = [
    "file_id",
    "dataset_branch",
    "file_name",
    "relative_path",
    "run_id",
    "workload",
    "source_id",
    "source_dataset",
    "task_type",
    "input_codec",
    "output_codec",
    "resolution",
    "duration_s",
    "row_count",
    "mean_power_pkg_W",
    "std_power_pkg_W",
    "mean_power_core_W",
    "mean_power_uncore_W",
    "mean_power_dram_W",
    "mean_cpu_util_pct",
    "mean_cpu_freq_MHz",
    "mean_cpu_temp_C",
    "mean_mem_percent",
    "active_only_row_count",
    "warmup_row_count",
    "cooldown_row_count",
    "phase_values",
    "audit_overall_pass",
    "audit_issue_count",
]

ADDED_SAMPLE_COLUMNS = [
    "dataset_branch",
    "file_name",
    "relative_path",
    "file_id",
    "audit_overall_pass",
    "audit_issue_count",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Combine audited thesis dataset CSV files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Raw dataset root (default: {DEFAULT_DATA_ROOT})",
    )
    parser.add_argument(
        "--generated",
        type=Path,
        default=DEFAULT_GENERATED_ROOT,
        help=f"Generated output root (default: {DEFAULT_GENERATED_ROOT})",
    )
    parser.add_argument(
        "--branch",
        choices=[BRANCH_ALL, "ffmpeg", "manual"],
        default=BRANCH_ALL,
        help="Dataset branch to combine.",
    )
    parser.add_argument(
        "--include-warnings",
        type=parse_bool_arg,
        default=True,
        help="Whether to include files that passed audit but still have warnings (true/false).",
    )
    parser.add_argument(
        "--output-format",
        choices=["csv"],
        default="csv",
        help="Output format. Only CSV is currently supported.",
    )
    return parser.parse_args()


def representative_value(df: "pd.DataFrame", column: str) -> str:
    """Return the first non-blank value from a DataFrame column."""
    if column not in df.columns:
        return ""
    return first_non_blank(df[column])


def append_csv(frame: "pd.DataFrame", output_path: Path, write_header: bool) -> None:
    """Append a DataFrame to a CSV, writing the header once."""
    mode = "w" if write_header else "a"
    frame.to_csv(output_path, index=False, encoding="utf-8-sig", mode=mode, header=write_header)


def build_union_columns(file_table: "pd.DataFrame", raw_root: Path) -> list[str]:
    """Build the union of source sample columns across the selected files."""
    ordered = list(EXPECTED_COLUMNS)
    seen = set(ordered)

    for _, row in file_table.iterrows():
        file_path = raw_root / Path(str(row["relative_path"]))
        header = read_header(file_path)
        for column in header:
            if column not in seen:
                ordered.append(column)
                seen.add(column)

    for column in ADDED_SAMPLE_COLUMNS:
        if column not in seen:
            ordered.append(column)
            seen.add(column)

    return ordered


def phase_count(df: "pd.DataFrame", phase_name: str) -> int:
    """Count rows for a given phase if the phase column is present."""
    if "phase" not in df.columns:
        return 0
    return int(df["phase"].astype(str).str.strip().str.lower().eq(phase_name).sum())


def build_run_summary_row(source_df: "pd.DataFrame", file_row: dict[str, Any]) -> dict[str, Any]:
    """Build one run-level summary row for a single file."""
    source_df = ensure_columns(source_df, EXPECTED_COLUMNS)
    elapsed = numeric_series(source_df["elapsed_s"]).dropna()
    duration_s = float(elapsed.iloc[-1] - elapsed.iloc[0]) if len(elapsed) >= 2 else None

    return {
        "file_id": file_row["file_id"],
        "dataset_branch": file_row["dataset_branch"],
        "file_name": file_row["file_name"],
        "relative_path": file_row["relative_path"],
        "run_id": representative_value(source_df, "run_id"),
        "workload": representative_value(source_df, "workload"),
        "source_id": representative_value(source_df, "source_id"),
        "source_dataset": representative_value(source_df, "source_dataset"),
        "task_type": representative_value(source_df, "task_type"),
        "input_codec": representative_value(source_df, "input_codec"),
        "output_codec": representative_value(source_df, "output_codec"),
        "resolution": representative_value(source_df, "resolution"),
        "duration_s": duration_s,
        "row_count": int(len(source_df)),
        "mean_power_pkg_W": series_mean(source_df["power_pkg_W"]),
        "std_power_pkg_W": series_std(source_df["power_pkg_W"]),
        "mean_power_core_W": series_mean(source_df["power_core_W"]),
        "mean_power_uncore_W": series_mean(source_df["power_uncore_W"]),
        "mean_power_dram_W": series_mean(source_df["power_dram_W"]),
        "mean_cpu_util_pct": series_mean(source_df["cpu_util_pct"]),
        "mean_cpu_freq_MHz": series_mean(source_df["cpu_freq_MHz"]),
        "mean_cpu_temp_C": series_mean(source_df["cpu_temp_C"]),
        "mean_mem_percent": series_mean(source_df["mem_percent"]),
        "active_only_row_count": phase_count(source_df, "active"),
        "warmup_row_count": phase_count(source_df, "warmup"),
        "cooldown_row_count": phase_count(source_df, "cooldown"),
        "phase_values": join_values(
            [item for item in sorted(source_df["phase"].dropna().astype(str).unique()) if item]
        )
        if "phase" in source_df.columns
        else "",
        "audit_overall_pass": bool(file_row["overall_pass"]),
        "audit_issue_count": int(file_row["issue_count"]),
    }


def prepare_file_table(manifest_df: "pd.DataFrame", audit_df: "pd.DataFrame", branch: str) -> "pd.DataFrame":
    """Merge manifest and audit tables into a single file-selection table."""
    keep_audit_columns = ["file_id", "overall_pass", "warning_count", "issue_count"]
    merged = manifest_df.merge(audit_df[keep_audit_columns], on="file_id", how="inner")
    if branch != BRANCH_ALL:
        merged = merged.loc[merged["dataset_branch"] == branch].copy()
    return merged.sort_values(["dataset_branch", "relative_path"]).reset_index(drop=True)


def main() -> None:
    """Entry point."""
    args = parse_args()
    require_dependencies("pandas")
    paths = ensure_generated_structure(args.generated)

    manifest_path = paths["manifests"] / "dataset_manifest.csv"
    audit_path = paths["audit"] / "dataset_audit_report.csv"

    if not manifest_path.exists():
        raise SystemExit(
            f"Manifest not found: {manifest_path}. Run audit_collected_traces.py first."
        )
    if not audit_path.exists():
        raise SystemExit(
            f"Audit report not found: {audit_path}. Run audit_collected_traces.py first."
        )

    manifest_df = load_csv(manifest_path)
    audit_df = load_csv(audit_path)
    file_table = prepare_file_table(manifest_df, audit_df, args.branch)

    if file_table.empty:
        log("No files matched the selected branch. Writing empty combined outputs.")

    eligible_mask = file_table["overall_pass"].fillna(False)
    if not args.include_warnings:
        eligible_mask &= file_table["warning_count"].fillna(0).eq(0)

    included_files = file_table.loc[eligible_mask].copy()
    excluded_files = file_table.loc[~eligible_mask].copy()

    log(
        "Combine selection: "
        f"eligible={len(included_files)}, excluded={len(excluded_files)}, include_warnings={args.include_warnings}"
    )

    # Branch-level diagnostics make unexpected filtering immediately visible.
    for branch_name in ["ffmpeg", "manual"]:
        branch_df = file_table.loc[file_table["dataset_branch"] == branch_name]
        branch_included = included_files.loc[included_files["dataset_branch"] == branch_name]
        branch_pass = branch_df.loc[branch_df["overall_pass"].fillna(False)]
        branch_warn = branch_df.loc[branch_df["warning_count"].fillna(0).gt(0)]
        log(
            f"{branch_name}: total={len(branch_df)}, pass={len(branch_pass)}, "
            f"warn={len(branch_warn)}, included={len(branch_included)}"
        )
        if not args.include_warnings and len(branch_pass) > 0 and len(branch_included) == 0:
            log(
                f"{branch_name}: all pass files were excluded because --include-warnings is false "
                "and every pass file still has warnings."
            )

    combined_root = paths["combined"]
    all_samples_path = combined_root / "all_samples.csv"
    ffmpeg_samples_path = combined_root / "ffmpeg_samples.csv"
    manual_samples_path = combined_root / "manual_samples.csv"
    run_summary_path = combined_root / "run_level_summary.csv"

    sample_columns = build_union_columns(included_files, args.root) if not included_files.empty else list(
        EXPECTED_COLUMNS + ADDED_SAMPLE_COLUMNS
    )

    output_targets = {
        "all": all_samples_path,
        "ffmpeg": ffmpeg_samples_path,
        "manual": manual_samples_path,
    }
    header_written = {key: False for key in output_targets}

    run_summary_rows: list[dict[str, Any]] = []

    for _, row in included_files.iterrows():
        file_path = args.root / Path(str(row["relative_path"]))
        log(f"Combining {row['relative_path']}")

        try:
            # Preserve raw metadata tokens such as "null" in combined outputs.
            source_df = load_csv(file_path, keep_default_na=False)
        except Exception as exc:  # pragma: no cover - data dependent
            log(f"Skipping {row['relative_path']} due to read error during combine: {exc}")
            continue

        source_df = source_df.copy()
        source_df["dataset_branch"] = row["dataset_branch"]
        source_df["file_name"] = row["file_name"]
        source_df["relative_path"] = row["relative_path"]
        source_df["file_id"] = row["file_id"]
        source_df["audit_overall_pass"] = bool(row["overall_pass"])
        source_df["audit_issue_count"] = int(row["issue_count"])
        source_df = source_df.reindex(columns=sample_columns)

        append_csv(source_df, output_targets["all"], write_header=not header_written["all"])
        header_written["all"] = True

        branch_name = str(row["dataset_branch"])
        append_csv(
            source_df,
            output_targets[branch_name],
            write_header=not header_written[branch_name],
        )
        header_written[branch_name] = True

        run_summary_rows.append(build_run_summary_row(source_df, row.to_dict()))

    for key, output_path in output_targets.items():
        if not header_written[key]:
            empty_df = pd.DataFrame(columns=sample_columns)
            save_dataframe(empty_df, output_path)

    run_summary_df = pd.DataFrame(run_summary_rows).reindex(columns=RUN_SUMMARY_COLUMNS)
    save_dataframe(run_summary_df, run_summary_path)

    if not excluded_files.empty:
        log("Excluded files:")
        for relative_path in excluded_files["relative_path"].astype(str).tolist():
            log(f"  {relative_path}")

    log(f"Saved combined all-samples CSV: {all_samples_path}")
    log(f"Saved combined ffmpeg CSV: {ffmpeg_samples_path}")
    log(f"Saved combined manual CSV: {manual_samples_path}")
    log(f"Saved run-level summary CSV: {run_summary_path}")
    log(
        "Combine summary: "
        f"included_files={len(included_files)}, excluded_files={len(excluded_files)}, "
        f"run_summary_rows={len(run_summary_df)}"
    )


if __name__ == "__main__":
    main()
