#!/usr/bin/env python3
"""
Run the official baseline machine-learning task suite on the windowed thesis dataset.
"""

from __future__ import annotations

# VIDEORAPL_STATIC_HELP_GUARD
import sys
if any(argument in {'-h', '--help'} for argument in sys.argv[1:]):
    print('Run the canonical baseline benchmark suite using 01_data/processed and 01_data/splits; outputs go to 02_results/baseline.')
    raise SystemExit(0)

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    import seaborn as sns

    SEABORN_AVAILABLE = True
except Exception:
    sns = None
    SEABORN_AVAILABLE = False

try:
    import joblib
except Exception:
    joblib = None

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
    XGBOOST_IMPORT_ERROR = None
except Exception as exc:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False
    XGBOOST_IMPORT_ERROR = str(exc)


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get("VIDEORAPL_DATA_ROOT", CODE_ROOT / ".." / "01_data")
).expanduser().resolve()
RESULTS_ROOT = Path(
    os.environ.get("VIDEORAPL_RESULTS_ROOT", CODE_ROOT / ".." / "02_results")
).expanduser().resolve()
FEATURES_CSV = DATA_ROOT / "processed" / "window_features.csv"
MANIFEST_CSV = DATA_ROOT / "processed" / "window_manifest.csv"
OUTPUT_ROOT = RESULTS_ROOT


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
WINDOW_INDEX_COLUMN = "window_dataset_index"
WINDOW_ID_COLUMN = "window_id"
FILE_ID_COLUMN = "trace_id"
RUN_ID_COLUMN = "trace_id"

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_STATE = 42

BASELINE_SUITE_DIRNAME = "baseline"
LOG_FILENAME = "baseline_suite.log"
TOP_LEVEL_SUMMARY_JSON = "baseline_suite_summary.json"
TOP_LEVEL_SUMMARY_MD = "baseline_suite_report.md"

SHARED_DIRNAME = "shared"
LOGS_DIRNAME = "logs"

TASK_FOLDER_NAMES = [
    "task_workload_all",
    "task_ffmpeg_task_type",
    "task_ffmpeg_decode_codec",
    "task_ffmpeg_encode_codec",
    "task_ffmpeg_transcode_target",
    "task_ffmpeg_resolution",
    "task_vlc_resolution",
    "task_youtube_resolution",
]

TASK_SUBDIRS = ["splits", "metrics", "figures", "models", "reports"]

SPLIT_FILE_NAMES = {"train": "train", "val": "val", "test": "test"}
REPORT_SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}

REQUIRED_SPLIT_COLUMNS = [
    FILE_ID_COLUMN,
    RUN_ID_COLUMN,
    "target_column",
    "target_label",
    "dataset_branch",
    "workload",
    "task_type",
    "input_codec",
    "output_codec",
    "resolution",
    "terminated_early",
    "split",
]

TASK_OVERVIEW_COLUMNS = [
    "task_name",
    "target",
    "subset_description",
    "number_of_windows_used",
    "number_of_files_used",
    "number_of_classes",
    "models_trained",
    "best_validation_macro_f1",
    "best_test_macro_f1",
    "best_model_name",
    "status",
]


TaskFilterResult = tuple[pd.DataFrame, dict[str, Any]]


@dataclass(frozen=True)
class TaskConfig:
    """Configuration for a single official baseline task."""

    task_name: str
    task_folder: str
    target_column: str
    subset_description: str
    purpose: str
    filter_fn: Callable[[pd.DataFrame], TaskFilterResult]
    minimum_classes: int = 2


def json_default(value: Any) -> Any:
    """Convert common numpy/pandas/path values into JSON-safe types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def save_json(path: Path, payload: Any) -> None:
    """Write JSON with stable indentation."""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with a trailing newline."""
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def ensure_split_fractions() -> None:
    """Validate the split fractions."""
    total = TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION
    if not np.isclose(total, 1.0):
        raise ValueError(
            f"Train/val/test fractions must sum to 1.0, got "
            f"{TRAIN_FRACTION} + {VAL_FRACTION} + {TEST_FRACTION} = {total}"
        )


def setup_output_structure(output_root: Path) -> dict[str, Any]:
    """Create the requested baseline-suite directory structure."""
    suite_root = output_root / BASELINE_SUITE_DIRNAME
    logs_dir = suite_root / LOGS_DIRNAME
    shared_dir = suite_root / SHARED_DIRNAME

    suite_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    task_dirs: dict[str, dict[str, Path]] = {}
    for task_folder in TASK_FOLDER_NAMES:
        task_root = suite_root / task_folder
        task_root.mkdir(parents=True, exist_ok=True)
        task_dirs[task_folder] = {"root": task_root}
        for subdir in TASK_SUBDIRS:
            path = task_root / subdir
            path.mkdir(parents=True, exist_ok=True)
            task_dirs[task_folder][subdir] = path

    return {
        "suite_root": suite_root,
        "logs": logs_dir,
        "shared": shared_dir,
        "tasks": task_dirs,
    }


def setup_logger(log_path: Path) -> logging.Logger:
    """Create a readable file logger and concise stdout logger."""
    logger = logging.getLogger("baseline-task-suite")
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

    return logger


def require_columns(frame: pd.DataFrame, required_columns: list[str], frame_name: str) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{frame_name} is missing required columns: {', '.join(sorted(missing))}")


def normalize_text_series(series: pd.Series) -> pd.Series:
    """Trim text values while keeping missing values as pd.NA."""
    normalized = series.astype("string").str.strip()
    return normalized.mask(normalized.eq(""), pd.NA)


def normalize_for_match(series: pd.Series) -> pd.Series:
    """Normalize text values for robust matching."""
    normalized = normalize_text_series(series)
    return normalized.str.lower()


def select_feature_columns(features_df: pd.DataFrame, logger: logging.Logger) -> list[str]:
    """Select engineered numeric feature columns from the feature CSV only."""
    excluded_exact = {
        WINDOW_INDEX_COLUMN,
        FILE_ID_COLUMN,
        RUN_ID_COLUMN,
        WINDOW_ID_COLUMN,
        "split",
        "target",
        "target_label",
    }
    excluded_fragments = ("_label", "_target", "target_", "_split", "split_")

    selected: list[str] = []
    dropped_non_numeric: list[str] = []
    dropped_metadata_like: list[str] = []

    for column in features_df.columns:
        if column in excluded_exact:
            dropped_metadata_like.append(column)
            continue
        lowered = column.lower()
        if any(fragment in lowered for fragment in excluded_fragments):
            dropped_metadata_like.append(column)
            continue

        numeric_series = pd.to_numeric(features_df[column], errors="coerce")
        original_non_null = int(features_df[column].notna().sum())
        numeric_non_null = int(numeric_series.notna().sum())

        if original_non_null > 0 and numeric_non_null == 0:
            dropped_non_numeric.append(column)
            continue
        if numeric_non_null == 0:
            logger.warning("Dropping feature column with no usable numeric values: %s", column)
            continue
        selected.append(column)

    if not selected:
        raise ValueError("No numeric engineered feature columns were available for modeling.")

    if dropped_non_numeric:
        logger.warning(
            "Dropped %s non-numeric feature columns: %s",
            len(dropped_non_numeric),
            ", ".join(dropped_non_numeric),
        )
    if dropped_metadata_like:
        logger.info(
            "Excluded %s metadata-like columns from X: %s",
            len(dropped_metadata_like),
            ", ".join(dropped_metadata_like),
        )

    return selected


def load_and_join_window_data(
    features_csv: Path,
    manifest_csv: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Load the feature and manifest CSVs, verify them, and join one-to-one."""
    if not features_csv.exists():
        raise FileNotFoundError(f"Features CSV not found: {features_csv}")
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")

    logger.info("Loading window features: %s", features_csv)
    features_df = pd.read_csv(features_csv, encoding="utf-8-sig", low_memory=False)
    logger.info("Loading window manifest: %s", manifest_csv)
    manifest_df = pd.read_csv(manifest_csv, encoding="utf-8-sig", low_memory=False)

    require_columns(features_df, [WINDOW_INDEX_COLUMN], "window_features.csv")
    require_columns(
        manifest_df,
        [WINDOW_INDEX_COLUMN, FILE_ID_COLUMN, RUN_ID_COLUMN],
        "window_manifest.csv",
    )

    if len(features_df) != len(manifest_df):
        raise ValueError(
            "Feature/manifest row count mismatch: "
            f"{len(features_df):,} vs {len(manifest_df):,}"
        )

    for frame_name, frame in (("features", features_df), ("manifest", manifest_df)):
        frame[WINDOW_INDEX_COLUMN] = pd.to_numeric(frame[WINDOW_INDEX_COLUMN], errors="raise").astype(np.int64)
        if frame[WINDOW_INDEX_COLUMN].duplicated().any():
            raise ValueError(f"{frame_name} dataset contains duplicate {WINDOW_INDEX_COLUMN} values.")

    features_df = features_df.sort_values(WINDOW_INDEX_COLUMN, kind="mergesort").reset_index(drop=True)
    manifest_df = manifest_df.sort_values(WINDOW_INDEX_COLUMN, kind="mergesort").reset_index(drop=True)

    joined_df = manifest_df.merge(
        features_df,
        on=WINDOW_INDEX_COLUMN,
        how="inner",
        validate="one_to_one",
        sort=True,
    )

    if len(joined_df) != len(features_df) or len(joined_df) != len(manifest_df):
        raise ValueError(
            "Joined dataframe did not preserve all rows after one-to-one merge. "
            f"features={len(features_df):,}, manifest={len(manifest_df):,}, joined={len(joined_df):,}"
        )

    sort_columns = [WINDOW_INDEX_COLUMN]
    if FILE_ID_COLUMN in joined_df.columns:
        sort_columns.append(FILE_ID_COLUMN)
    if WINDOW_ID_COLUMN in joined_df.columns:
        sort_columns.append(WINDOW_ID_COLUMN)

    joined_df = joined_df.sort_values(sort_columns, kind="mergesort", na_position="last").reset_index(drop=True)

    feature_columns = select_feature_columns(features_df, logger)
    join_summary = {
        "features_rows": int(len(features_df)),
        "manifest_rows": int(len(manifest_df)),
        "joined_rows": int(len(joined_df)),
        "unique_files": int(joined_df[FILE_ID_COLUMN].nunique(dropna=True)),
        "feature_columns_selected": int(len(feature_columns)),
    }

    logger.info(
        "Joined %s windows across %s files with %s numeric feature columns.",
        f"{join_summary['joined_rows']:,}",
        f"{join_summary['unique_files']:,}",
        f"{join_summary['feature_columns_selected']:,}",
    )
    return joined_df, features_df, manifest_df, feature_columns, join_summary


def save_shared_artifacts(
    joined_df: pd.DataFrame,
    features_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    feature_columns: list[str],
    shared_dir: Path,
) -> dict[str, str]:
    """Save shared suite artifacts."""
    feature_columns_path = shared_dir / "feature_columns.json"
    joined_columns_path = shared_dir / "joined_dataframe_columns.csv"

    save_json(feature_columns_path, feature_columns)

    feature_only = set(features_df.columns) - {WINDOW_INDEX_COLUMN}
    manifest_only = set(manifest_df.columns) - {WINDOW_INDEX_COLUMN}
    both = set(features_df.columns) & set(manifest_df.columns)

    inventory_rows: list[dict[str, Any]] = []
    for column in joined_df.columns:
        if column == WINDOW_INDEX_COLUMN and column in both:
            source = "shared_join_key"
        elif column in feature_only:
            source = "features"
        elif column in manifest_only:
            source = "manifest"
        else:
            source = "unknown"
        inventory_rows.append(
            {
                "column_name": column,
                "source": source,
                "dtype": str(joined_df[column].dtype),
                "is_feature_column": bool(column in feature_columns),
            }
        )

    pd.DataFrame(inventory_rows).to_csv(joined_columns_path, index=False, encoding="utf-8-sig")
    return {
        "feature_columns_json": str(feature_columns_path),
        "joined_dataframe_columns_csv": str(joined_columns_path),
    }


def filter_workload_all(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 1: all rows with non-missing workload."""
    workload = normalize_text_series(joined_df["workload"])
    mask = workload.notna()
    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Used all rows with non-missing workload."]}


def filter_ffmpeg_task_type(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 2: FFmpeg-only task-type classification."""
    branch = normalize_for_match(joined_df["dataset_branch"])
    task_type = normalize_text_series(joined_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.notna()
    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered dataset_branch == 'ffmpeg' and non-missing task_type."]}


def filter_ffmpeg_decode_codec(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 3: FFmpeg decode/decoding codec classification."""
    branch = normalize_for_match(joined_df["dataset_branch"])
    task_type = normalize_for_match(joined_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"decode", "decoding"})
    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'decode', 'decoding'}."]}


def filter_ffmpeg_encode_codec(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 4: FFmpeg encode/encoding codec classification."""
    branch = normalize_for_match(joined_df["dataset_branch"])
    task_type = normalize_for_match(joined_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"encode", "encoding"})
    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'encode', 'encoding'}."]}


def filter_ffmpeg_transcode_codec(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 5: FFmpeg transcode/transcoding codec classification."""
    branch = normalize_for_match(joined_df["dataset_branch"])
    task_type = normalize_for_match(joined_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"transcode", "transcoding"})
    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'transcode', 'transcoding'}."]}


def filter_ffmpeg_resolution(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 6: FFmpeg-only resolution classification."""
    branch = normalize_for_match(joined_df["dataset_branch"])
    mask = branch.eq("ffmpeg")
    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered dataset_branch == 'ffmpeg'."]}


def filter_vlc_resolution(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 7: VLC-only resolution classification with robust workload matching."""
    workload = normalize_for_match(joined_df["workload"])
    notes: list[str] = []

    if workload.eq("vlc_playback").any():
        mask = workload.eq("vlc_playback")
        notes.append("Matched exact workload 'vlc_playback'.")
    else:
        mask = workload.fillna("").str.contains("vlc", regex=False)
        notes.append("Exact workload 'vlc_playback' not found; used fallback workload match containing 'vlc'.")

    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": notes}


def filter_youtube_resolution(joined_df: pd.DataFrame) -> TaskFilterResult:
    """Task 8: YouTube-only resolution classification with robust workload matching."""
    workload = normalize_for_match(joined_df["workload"])
    notes: list[str] = []

    if workload.eq("youtube_video").any():
        mask = workload.eq("youtube_video")
        notes.append("Matched exact workload 'youtube_video'.")
    else:
        mask = workload.fillna("").str.contains("youtube", regex=False)
        notes.append("Exact workload 'youtube_video' not found; used fallback workload match containing 'youtube'.")

    filtered = joined_df.loc[mask].copy()
    return filtered, {"filter_notes": notes}


def build_task_configs() -> list[TaskConfig]:
    """Define the official baseline tasks in the required order."""
    return [
        TaskConfig(
            task_name="TASK 1: workload classification on all data",
            task_folder="task_workload_all",
            target_column="workload",
            subset_description="All rows with non-missing workload.",
            purpose="Main live-activity/workload identification task.",
            filter_fn=filter_workload_all,
        ),
        TaskConfig(
            task_name="TASK 2: FFmpeg task-type classification",
            task_folder="task_ffmpeg_task_type",
            target_column="task_type",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type is non-missing.",
            purpose="Distinguish decode vs encode vs transcode.",
            filter_fn=filter_ffmpeg_task_type,
        ),
        TaskConfig(
            task_name="TASK 3: FFmpeg decoding codec classification",
            task_folder="task_ffmpeg_decode_codec",
            target_column="input_codec",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type is decode/decoding.",
            purpose="Classify codec for decoding runs.",
            filter_fn=filter_ffmpeg_decode_codec,
        ),
        TaskConfig(
            task_name="TASK 4: FFmpeg encoding codec classification",
            task_folder="task_ffmpeg_encode_codec",
            target_column="output_codec",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type is encode/encoding.",
            purpose="Classify codec for encoding runs.",
            filter_fn=filter_ffmpeg_encode_codec,
        ),
        TaskConfig(
            task_name="TASK 5: FFmpeg transcoding target-codec classification",
            task_folder="task_ffmpeg_transcode_target",
            target_column="output_codec",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type is transcode/transcoding.",
            purpose="Classify transcoding target codec.",
            filter_fn=filter_ffmpeg_transcode_codec,
        ),
        TaskConfig(
            task_name="TASK 6: FFmpeg resolution classification",
            task_folder="task_ffmpeg_resolution",
            target_column="resolution",
            subset_description="Rows where dataset_branch == 'ffmpeg'.",
            purpose="Determine whether trace windows contain resolution information in controlled FFmpeg runs.",
            filter_fn=filter_ffmpeg_resolution,
        ),
        TaskConfig(
            task_name="TASK 7: VLC-only resolution classification",
            task_folder="task_vlc_resolution",
            target_column="resolution",
            subset_description="Rows where workload corresponds to VLC playback.",
            purpose="Estimate VLC playback resolution from live-like local playback windows.",
            filter_fn=filter_vlc_resolution,
        ),
        TaskConfig(
            task_name="TASK 8: YouTube-only resolution classification",
            task_folder="task_youtube_resolution",
            target_column="resolution",
            subset_description="Rows where workload corresponds to YouTube.",
            purpose="Estimate YouTube playback resolution from live-like streamed windows.",
            filter_fn=filter_youtube_resolution,
        ),
    ]


def first_non_missing(series: pd.Series) -> Any:
    """Return the first non-missing, non-blank value from a Series."""
    for value in series:
        if pd.isna(value):
            continue
        if isinstance(value, (np.bool_, bool)):
            return bool(value)
        text = str(value).strip()
        if text == "":
            continue
        return value.item() if hasattr(value, "item") else value
    return pd.NA


def prepare_task_dataframe(
    joined_df: pd.DataFrame,
    config: TaskConfig,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply task filtering and normalize the target column."""
    if config.target_column not in joined_df.columns:
        raise KeyError(f"Target column '{config.target_column}' is missing from the joined dataframe.")
    if FILE_ID_COLUMN not in joined_df.columns:
        raise KeyError(f"Required column '{FILE_ID_COLUMN}' is missing from the joined dataframe.")

    filtered_df, filter_summary = config.filter_fn(joined_df)
    filtered_df = filtered_df.copy()

    pre_drop_rows = len(filtered_df)
    filtered_df[FILE_ID_COLUMN] = normalize_text_series(filtered_df[FILE_ID_COLUMN])
    filtered_df[config.target_column] = normalize_text_series(filtered_df[config.target_column])

    dropped_missing_file_id = int(filtered_df[FILE_ID_COLUMN].isna().sum())
    dropped_missing_target = int(filtered_df[config.target_column].isna().sum())

    filtered_df = filtered_df.loc[
        filtered_df[FILE_ID_COLUMN].notna() & filtered_df[config.target_column].notna()
    ].copy()

    filtered_df["target_column"] = config.target_column
    filtered_df["target_label"] = filtered_df[config.target_column].astype(str)

    sort_columns = [FILE_ID_COLUMN]
    if WINDOW_INDEX_COLUMN in filtered_df.columns:
        sort_columns.append(WINDOW_INDEX_COLUMN)
    if WINDOW_ID_COLUMN in filtered_df.columns:
        sort_columns.append(WINDOW_ID_COLUMN)

    filtered_df = filtered_df.sort_values(sort_columns, kind="mergesort", na_position="last").reset_index(drop=True)
    filtered_df["_task_row_index"] = np.arange(len(filtered_df), dtype=np.int64)

    summary = {
        "rows_before_drop_missing": int(pre_drop_rows),
        "rows_after_drop_missing": int(len(filtered_df)),
        "dropped_missing_file_id": dropped_missing_file_id,
        "dropped_missing_target": dropped_missing_target,
        **filter_summary,
    }
    logger.info(
        "Prepared task subset '%s': %s rows before drops, %s rows after drops.",
        config.task_folder,
        f"{pre_drop_rows:,}",
        f"{len(filtered_df):,}",
    )
    return filtered_df, summary


def build_file_level_table(task_df: pd.DataFrame, target_column: str, logger: logging.Logger) -> pd.DataFrame:
    """Aggregate a task dataframe to one row per file while preserving metadata."""
    consistency_columns = [
        target_column,
        "trace_id",
        "dataset_branch",
        "workload",
        "task_type",
        "input_codec",
        "output_codec",
        "resolution",
        "terminated_early",
    ]

    for column in consistency_columns:
        if column not in task_df.columns:
            continue
        uniques = task_df.groupby(FILE_ID_COLUMN, sort=True)[column].nunique(dropna=False)
        inconsistent = uniques[uniques > 1]
        if not inconsistent.empty and column == target_column:
            examples = ", ".join(inconsistent.index.astype(str).tolist()[:10])
            raise ValueError(
                f"Target column '{target_column}' varies within trace_id for {len(inconsistent):,} files. "
                f"Examples: {examples}"
            )
        if not inconsistent.empty:
            logger.warning(
                "Metadata column '%s' varies within %s files; using first non-missing value.",
                column,
                f"{len(inconsistent):,}",
            )

    agg_map: dict[str, Any] = {
        "target_label": ("target_label", "first"),
        "window_count": (WINDOW_INDEX_COLUMN, "size"),
    }

    for column in ["trace_id", "dataset_branch", "workload", "task_type", "input_codec", "output_codec", "resolution", "terminated_early"]:
        if column in task_df.columns:
            agg_map[column] = (column, first_non_missing)

    file_df = (
        task_df.groupby(FILE_ID_COLUMN, sort=True)
        .agg(**agg_map)
        .reset_index()
        .assign(target_column=target_column)
        .sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort")
        .reset_index(drop=True)
    )

    file_df = file_df[[
        FILE_ID_COLUMN,
        "trace_id",
        "target_column",
        "target_label",
        "dataset_branch",
        "workload",
        "task_type",
        "input_codec",
        "output_codec",
        "resolution",
        "terminated_early",
        "window_count",
    ]]
    return file_df


def save_value_count_csv(frame: pd.DataFrame, column: str, output_path: Path) -> Path:
    """Save value counts for a metadata column."""
    if column not in frame.columns:
        pd.DataFrame(columns=[column, "count"]).to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path

    values = normalize_text_series(frame[column]).fillna("missing")
    counts_df = (
        values.value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="count")
        .sort_values(["count", column], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    counts_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def plot_class_distribution(
    counts_df: pd.DataFrame,
    value_col: str,
    title: str,
    output_path: Path,
) -> None:
    """Save a clean class-distribution bar plot."""
    plot_df = counts_df.copy()
    plot_df["target_label"] = plot_df["target_label"].astype(str)

    fig_width = max(8.0, min(18.0, 0.7 * max(1, len(plot_df))))
    fig, ax = plt.subplots(figsize=(fig_width, 6.0))

    if SEABORN_AVAILABLE and sns is not None:
        sns.barplot(data=plot_df, x="target_label", y=value_col, ax=ax, color="#4C78A8")
    else:
        ax.bar(plot_df["target_label"], plot_df[value_col], color="#4C78A8")

    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_pre_split_distributions(
    task_df: pd.DataFrame,
    file_df: pd.DataFrame,
    task_dirs: dict[str, Path],
) -> dict[str, str]:
    """Save required class counts and additional pre-split distributions."""
    metrics_dir = task_dirs["metrics"]
    figures_dir = task_dirs["figures"]

    class_window_counts = (
        task_df["target_label"]
        .value_counts(dropna=False)
        .rename_axis("target_label")
        .reset_index(name="window_count")
        .sort_values(["window_count", "target_label"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    class_file_counts = (
        file_df["target_label"]
        .value_counts(dropna=False)
        .rename_axis("target_label")
        .reset_index(name="file_count")
        .sort_values(["file_count", "target_label"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )

    class_window_path = metrics_dir / "class_counts_by_window.csv"
    class_file_path = metrics_dir / "class_counts_by_file.csv"
    class_window_counts.to_csv(class_window_path, index=False, encoding="utf-8-sig")
    class_file_counts.to_csv(class_file_path, index=False, encoding="utf-8-sig")

    dataset_branch_path = save_value_count_csv(task_df, "dataset_branch", metrics_dir / "dataset_branch_distribution.csv")
    terminated_early_path = save_value_count_csv(task_df, "terminated_early", metrics_dir / "terminated_early_distribution.csv")
    resolution_path = None
    if "resolution" in task_df.columns:
        resolution_path = save_value_count_csv(task_df, "resolution", metrics_dir / "resolution_distribution.csv")

    plot_class_distribution(
        counts_df=class_window_counts,
        value_col="window_count",
        title="Class Distribution by Window",
        output_path=figures_dir / "class_distribution_by_window.png",
    )
    plot_class_distribution(
        counts_df=class_file_counts.rename(columns={"file_count": "window_count"}),
        value_col="window_count",
        title="Class Distribution by File",
        output_path=figures_dir / "class_distribution_by_file.png",
    )

    artifacts = {
        "class_counts_by_window_csv": str(class_window_path),
        "class_counts_by_file_csv": str(class_file_path),
        "dataset_branch_distribution_csv": str(dataset_branch_path),
        "terminated_early_distribution_csv": str(terminated_early_path),
    }
    if resolution_path is not None:
        artifacts["resolution_distribution_csv"] = str(resolution_path)
    return artifacts


def deterministic_classwise_split(file_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically split files class-by-class, keeping very rare classes in train only."""
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    grouped = file_df.groupby("target_label", sort=True)
    for class_index, (_, group) in enumerate(grouped):
        class_df = group.sort_values(FILE_ID_COLUMN, kind="mergesort").reset_index(drop=True)
        n_files = len(class_df)

        if n_files < 3:
            train_parts.append(class_df.copy())
            continue

        rng = np.random.default_rng(RANDOM_STATE + class_index)
        shuffled_idx = rng.permutation(n_files)
        class_df = class_df.iloc[shuffled_idx].reset_index(drop=True)

        n_test = max(1, int(round(n_files * TEST_FRACTION)))
        n_val = max(1, int(round(n_files * VAL_FRACTION)))

        while (n_test + n_val) > (n_files - 1):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break

        n_train = n_files - n_val - n_test
        if n_train < 1:
            n_train = 1
            remaining = n_files - n_train
            n_val = max(1, remaining // 2)
            n_test = remaining - n_val

        train_parts.append(class_df.iloc[:n_train].copy())
        val_parts.append(class_df.iloc[n_train : n_train + n_val].copy())
        test_parts.append(class_df.iloc[n_train + n_val :].copy())

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else file_df.iloc[0:0].copy()
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else file_df.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else file_df.iloc[0:0].copy()

    return (
        train_df.sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort").reset_index(drop=True),
        val_df.sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort").reset_index(drop=True),
        test_df.sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort").reset_index(drop=True),
    )


def validate_file_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Ensure split file IDs are mutually exclusive."""
    file_sets = {
        split_name: set(frame[FILE_ID_COLUMN].astype(str))
        for split_name, frame in splits.items()
    }
    if file_sets["train"] & file_sets["val"]:
        raise ValueError("File-level leakage detected between train and val splits.")
    if file_sets["train"] & file_sets["test"]:
        raise ValueError("File-level leakage detected between train and test splits.")
    if file_sets["val"] & file_sets["test"]:
        raise ValueError("File-level leakage detected between val and test splits.")


def split_file_level_data(
    file_df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Create leakage-safe file-level train/val/test splits for one task."""
    if file_df.empty:
        raise ValueError("No file-level rows are available after filtering.")
    if len(file_df) < 3:
        raise ValueError(f"Too few files ({len(file_df):,}) remain for train/val/test splitting.")

    class_counts = file_df["target_label"].value_counts().sort_index()
    rare_classes = class_counts[class_counts < 3].to_dict()

    common_df = file_df.loc[~file_df["target_label"].isin(rare_classes.keys())].copy()
    rare_df = file_df.loc[file_df["target_label"].isin(rare_classes.keys())].copy()

    split_method = "two_stage_stratified_file_split"
    split_notes: list[str] = []

    if rare_classes:
        split_notes.append(
            "Classes with fewer than 3 files were kept in train only: "
            + ", ".join(f"{label}={count}" for label, count in rare_classes.items())
        )
        logger.warning(split_notes[-1])

    if common_df.empty:
        raise ValueError(
            "No classes with at least 3 files remained after rare-class handling; cannot build reliable train/val/test splits."
        )

    try:
        train_val_df, test_df = train_test_split(
            common_df,
            test_size=TEST_FRACTION,
            random_state=RANDOM_STATE,
            shuffle=True,
            stratify=common_df["target_label"],
        )

        relative_val_fraction = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=relative_val_fraction,
            random_state=RANDOM_STATE,
            shuffle=True,
            stratify=train_val_df["target_label"],
        )
    except ValueError as exc:
        split_method = "deterministic_classwise_fallback"
        split_notes.append(f"Stratified splitting was not feasible; used deterministic classwise fallback. Reason: {exc}")
        logger.warning(split_notes[-1])
        train_df, val_df, test_df = deterministic_classwise_split(common_df)

    if not rare_df.empty:
        train_df = pd.concat([train_df, rare_df], ignore_index=True)

    splits = {
        "train": train_df.sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort").reset_index(drop=True),
        "val": val_df.sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort").reset_index(drop=True),
        "test": test_df.sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort").reset_index(drop=True),
    }

    validate_file_splits(splits)

    if any(frame.empty for frame in splits.values()):
        empty_names = [name for name, frame in splits.items() if frame.empty]
        raise ValueError(f"At least one split is empty after file-level splitting: {', '.join(empty_names)}")

    train_labels = set(splits["train"]["target_label"].astype(str))
    eval_labels = set(splits["val"]["target_label"].astype(str)) | set(splits["test"]["target_label"].astype(str))
    unseen_eval_labels = sorted(eval_labels - train_labels)
    if unseen_eval_labels:
        raise ValueError(
            "Validation/test splits contain labels unseen in training, which would break evaluation: "
            + ", ".join(unseen_eval_labels)
        )

    if len(train_labels) < 2:
        raise ValueError("Training split contains fewer than 2 classes; classifiers cannot be trained reliably.")

    split_summary = {
        "split_method": split_method,
        "split_notes": split_notes,
        "rare_classes_train_only": {str(label): int(count) for label, count in rare_classes.items()},
        "file_counts": {
            split_name: int(len(frame))
            for split_name, frame in splits.items()
        },
        "window_counts": None,
    }
    return splits, split_summary


def build_window_splits(task_df: pd.DataFrame, file_splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Project file-level split membership back to the window level."""
    window_splits: dict[str, pd.DataFrame] = {}
    for split_name, file_frame in file_splits.items():
        file_ids = set(file_frame[FILE_ID_COLUMN].astype(str))
        split_df = (
            task_df.loc[task_df[FILE_ID_COLUMN].astype(str).isin(file_ids)]
            .copy()
            .assign(split=split_name)
            .sort_values([FILE_ID_COLUMN, WINDOW_INDEX_COLUMN], kind="mergesort")
            .reset_index(drop=True)
        )
        window_splits[split_name] = split_df

    total_windows = sum(len(frame) for frame in window_splits.values())
    if total_windows != len(task_df):
        raise ValueError(
            f"Window split membership does not cover the full task dataframe. Expected {len(task_df):,}, got {total_windows:,}."
        )

    return window_splits


def finalize_split_frames(
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Add split labels and reduce to required columns for exported split tables."""
    export_file_splits: dict[str, pd.DataFrame] = {}
    export_window_splits: dict[str, pd.DataFrame] = {}

    for split_name, file_frame in file_splits.items():
        export_file_splits[split_name] = (
            file_frame.copy()
            .assign(split=split_name)
            .reindex(columns=REQUIRED_SPLIT_COLUMNS + ["window_count"])
            .sort_values(["target_label", FILE_ID_COLUMN], kind="mergesort")
            .reset_index(drop=True)
        )

    for split_name, window_frame in window_splits.items():
        window_columns = REQUIRED_SPLIT_COLUMNS.copy()
        for optional_column in [WINDOW_INDEX_COLUMN, WINDOW_ID_COLUMN, "window_index_within_file"]:
            if optional_column in window_frame.columns:
                window_columns.append(optional_column)
        export_window_splits[split_name] = (
            window_frame.copy()
            .reindex(columns=window_columns)
            .sort_values([FILE_ID_COLUMN, WINDOW_INDEX_COLUMN], kind="mergesort")
            .reset_index(drop=True)
        )

    return export_file_splits, export_window_splits


def save_split_tables(
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    split_summary: dict[str, Any],
    task_dirs: dict[str, Path],
) -> dict[str, str]:
    """Save train/val/test split tables and split summary JSON."""
    splits_dir = task_dirs["splits"]
    artifacts: dict[str, str] = {}

    for split_name, short_name in SPLIT_FILE_NAMES.items():
        file_path = splits_dir / f"{short_name}_files.csv"
        window_path = splits_dir / f"{short_name}_windows.csv"
        file_splits[split_name].to_csv(file_path, index=False, encoding="utf-8-sig")
        window_splits[split_name].to_csv(window_path, index=False, encoding="utf-8-sig")
        artifacts[f"{split_name}_files_csv"] = str(file_path)
        artifacts[f"{split_name}_windows_csv"] = str(window_path)

    split_summary_path = splits_dir / "split_summary.json"
    save_json(split_summary_path, split_summary)
    artifacts["split_summary_json"] = str(split_summary_path)
    return artifacts


def build_model_specs(num_classes: int) -> list[dict[str, Any]]:
    """Build the required baseline model configurations."""
    models: list[dict[str, Any]] = [
        {
            "name": "logistic_regression",
            "required": True,
            "estimator": Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=2000,
                            solver="lbfgs",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "name": "random_forest",
            "required": True,
            "estimator": Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=400,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        {
            "name": "gradient_boosting",
            "required": True,
            "estimator": Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
        },
    ]

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        xgb_kwargs: dict[str, Any] = {
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": 0,
            "tree_method": "hist",
        }
        if num_classes == 2:
            xgb_kwargs["objective"] = "binary:logistic"
            xgb_kwargs["eval_metric"] = "logloss"
        else:
            xgb_kwargs["objective"] = "multi:softprob"
            xgb_kwargs["eval_metric"] = "mlogloss"
            xgb_kwargs["num_class"] = num_classes

        models.append(
            {
                "name": "xgboost",
                "required": False,
                "estimator": Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("model", XGBClassifier(**xgb_kwargs)),
                    ]
                ),
            }
        )

    return models


def evaluate_predictions(
    y_true_labels: np.ndarray,
    y_pred_labels: np.ndarray,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, list[str], dict[str, Any], str]:
    """Compute overall metrics, per-class metrics, confusion matrix, and reports."""
    y_true = np.asarray(y_true_labels, dtype=str)
    y_pred = np.asarray(y_pred_labels, dtype=str)

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    present_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        zero_division=0,
    )
    conf_mat = confusion_matrix(y_true, y_pred, labels=present_labels)

    per_class_rows: list[dict[str, Any]] = []
    for label in present_labels:
        row = report_dict.get(label, {})
        per_class_rows.append(
            {
                "class_label": label,
                "precision": float(row.get("precision", 0.0)),
                "recall": float(row.get("recall", 0.0)),
                "f1": float(row.get("f1-score", 0.0)),
                "support": int(row.get("support", 0)),
            }
        )

    overall_metrics = {
        "accuracy": accuracy,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }
    per_class_df = pd.DataFrame(per_class_rows)
    return overall_metrics, per_class_df, conf_mat, present_labels, report_dict, report_text


def save_confusion_matrix_figure(
    conf_mat: np.ndarray,
    class_labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Render and save a publication-ready confusion matrix figure."""
    n_labels = max(1, len(class_labels))
    fig_size = max(7.0, min(16.0, 0.85 * n_labels))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    if SEABORN_AVAILABLE and sns is not None:
        sns.heatmap(
            conf_mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels,
            cbar=True,
            ax=ax,
        )
    else:
        image = ax.imshow(conf_mat, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        threshold = conf_mat.max() / 2.0 if conf_mat.size else 0.0
        for i in range(conf_mat.shape[0]):
            for j in range(conf_mat.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{conf_mat[i, j]}",
                    ha="center",
                    va="center",
                    color="white" if conf_mat[i, j] > threshold else "black",
                    fontsize=8,
                )
        ax.set_xticks(np.arange(n_labels))
        ax.set_yticks(np.arange(n_labels))
        ax.set_xticklabels(class_labels)
        ax.set_yticklabels(class_labels)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_model_artifact(
    estimator: Pipeline,
    model_name: str,
    feature_columns: list[str],
    label_encoder: LabelEncoder,
    output_path: Path,
    logger: logging.Logger,
) -> str | None:
    """Save a trained model artifact if joblib is available."""
    if joblib is None:
        logger.warning("joblib is unavailable; skipping model serialization for %s.", model_name)
        return None

    artifact = {
        "model_name": model_name,
        "feature_columns": feature_columns,
        "class_names": label_encoder.classes_.tolist(),
        "estimator": estimator,
    }
    joblib.dump(artifact, output_path)
    return str(output_path)


def save_predicted_probabilities(
    estimator: Pipeline,
    X_split: pd.DataFrame,
    split_frame: pd.DataFrame,
    class_names: list[str],
    y_true_labels: np.ndarray,
    y_pred_labels: np.ndarray,
    output_path: Path,
) -> str:
    """Save predicted probabilities when available."""
    probabilities = estimator.predict_proba(X_split)
    probability_columns = [f"prob_{class_name}" for class_name in class_names]

    output_df = pd.DataFrame(probabilities, columns=probability_columns)
    metadata_columns = [WINDOW_INDEX_COLUMN, WINDOW_ID_COLUMN, FILE_ID_COLUMN, RUN_ID_COLUMN]
    for column in reversed(metadata_columns):
        if column in split_frame.columns:
            output_df.insert(0, column, split_frame[column].to_numpy())

    output_df["true_label"] = np.asarray(y_true_labels, dtype=str)
    output_df["predicted_label"] = np.asarray(y_pred_labels, dtype=str)
    output_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return str(output_path)


def fit_and_evaluate_models(
    task_df: pd.DataFrame,
    feature_columns: list[str],
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    task_dirs: dict[str, Path],
    logger: logging.Logger,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Train the required models and save all task-level outputs."""
    metrics_dir = task_dirs["metrics"]
    figures_dir = task_dirs["figures"]
    models_dir = task_dirs["models"]
    reports_dir = task_dirs["reports"]

    train_idx = window_splits["train"]["_task_row_index"].to_numpy(dtype=np.int64)
    val_idx = window_splits["val"]["_task_row_index"].to_numpy(dtype=np.int64)
    test_idx = window_splits["test"]["_task_row_index"].to_numpy(dtype=np.int64)

    X_train = task_df.loc[train_idx, feature_columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    X_val = task_df.loc[val_idx, feature_columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    X_test = task_df.loc[test_idx, feature_columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)

    y_train_labels = window_splits["train"]["target_label"].astype(str).to_numpy()
    y_val_labels = window_splits["val"]["target_label"].astype(str).to_numpy()
    y_test_labels = window_splits["test"]["target_label"].astype(str).to_numpy()

    label_encoder = LabelEncoder()
    label_encoder.fit(y_train_labels)

    if len(label_encoder.classes_) < 2:
        raise ValueError("Training split contains fewer than 2 target classes.")

    y_train = label_encoder.transform(y_train_labels)
    y_val = label_encoder.transform(y_val_labels)
    y_test = label_encoder.transform(y_test_labels)

    model_specs = build_model_specs(num_classes=len(label_encoder.classes_))
    if not XGBOOST_AVAILABLE:
        logger.warning("XGBoost is unavailable; skipping it safely. Reason: %s", XGBOOST_IMPORT_ERROR)

    overall_rows: list[dict[str, Any]] = []
    per_class_by_split: dict[str, list[dict[str, Any]]] = {"val": [], "test": []}
    model_summaries: list[dict[str, Any]] = []
    trained_models: list[str] = []

    split_eval_payload = {
        "val": (X_val, y_val, y_val_labels, window_splits["val"]),
        "test": (X_test, y_test, y_test_labels, window_splits["test"]),
    }

    for spec in model_specs:
        model_name = spec["name"]
        estimator = spec["estimator"]
        logger.info("Training model: %s", model_name)

        try:
            estimator.fit(X_train, y_train)
        except Exception as exc:
            logger.exception("Training failed for model '%s'.", model_name)
            if spec["required"]:
                raise RuntimeError(f"Required model '{model_name}' failed during training.") from exc
            model_summaries.append(
                {
                    "model_name": model_name,
                    "status": "skipped_after_failure",
                    "error": str(exc),
                }
            )
            continue

        trained_models.append(model_name)
        model_path = save_model_artifact(
            estimator=estimator,
            model_name=model_name,
            feature_columns=feature_columns,
            label_encoder=label_encoder,
            output_path=models_dir / f"{model_name}.joblib",
            logger=logger,
        )

        model_artifacts: dict[str, Any] = {
            "model_name": model_name,
            "status": "trained",
            "model_path": model_path,
            "splits": {},
        }

        for split_name, (X_split, y_split, y_split_labels, split_frame) in split_eval_payload.items():
            y_pred_encoded = np.asarray(estimator.predict(X_split), dtype=int)
            y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

            overall_metrics, per_class_df, conf_mat, conf_labels, report_dict, report_text = evaluate_predictions(
                y_true_labels=y_split_labels,
                y_pred_labels=y_pred_labels,
            )

            report_split_name = REPORT_SPLIT_NAMES[split_name]
            overall_rows.append(
                {
                    "model_name": model_name,
                    "split": report_split_name,
                    "n_windows": int(len(split_frame)),
                    "n_files": int(len(file_splits[split_name])),
                    **overall_metrics,
                }
            )

            if not per_class_df.empty:
                per_class_df = per_class_df.assign(model_name=model_name, split=report_split_name)
                per_class_by_split[split_name].extend(per_class_df.to_dict(orient="records"))

            report_path = reports_dir / f"classification_report_{model_name}_{report_split_name}.txt"
            conf_csv_path = metrics_dir / f"confusion_matrix_{model_name}_{report_split_name}.csv"
            conf_png_path = figures_dir / f"confusion_matrix_{model_name}_{report_split_name}.png"

            write_text(report_path, report_text)
            pd.DataFrame(conf_mat, index=conf_labels, columns=conf_labels).to_csv(
                conf_csv_path,
                encoding="utf-8-sig",
            )
            save_confusion_matrix_figure(
                conf_mat=conf_mat,
                class_labels=conf_labels,
                title=f"{model_name} {report_split_name.capitalize()} Confusion Matrix",
                output_path=conf_png_path,
            )

            probability_path = None
            if hasattr(estimator, "predict_proba"):
                try:
                    probability_path = save_predicted_probabilities(
                        estimator=estimator,
                        X_split=X_split,
                        split_frame=split_frame,
                        class_names=label_encoder.classes_.tolist(),
                        y_true_labels=y_split_labels,
                        y_pred_labels=y_pred_labels,
                        output_path=metrics_dir / f"predicted_probabilities_{model_name}_{report_split_name}.csv",
                    )
                except Exception as exc:
                    logger.warning(
                        "Could not save predicted probabilities for model '%s' on split '%s': %s",
                        model_name,
                        report_split_name,
                        exc,
                    )

            model_artifacts["splits"][report_split_name] = {
                "metrics": overall_metrics,
                "classification_report_txt": str(report_path),
                "confusion_matrix_csv": str(conf_csv_path),
                "confusion_matrix_png": str(conf_png_path),
                "predicted_probabilities_csv": probability_path,
                "classification_report_json": report_dict,
            }

        model_summaries.append(model_artifacts)

    if not trained_models:
        raise RuntimeError("No baseline models were successfully trained for this task.")

    overall_metrics_df = (
        pd.DataFrame(overall_rows)
        .sort_values(["split", "macro_f1", "weighted_f1", "model_name"], ascending=[True, False, False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    overall_metrics_path = metrics_dir / "overall_metrics.csv"
    overall_metrics_df.to_csv(overall_metrics_path, index=False, encoding="utf-8-sig")

    if per_class_by_split["val"]:
        per_class_val_df = pd.DataFrame(per_class_by_split["val"]).sort_values(
            ["model_name", "class_label"],
            kind="mergesort",
        ).reset_index(drop=True)
    else:
        per_class_val_df = pd.DataFrame(columns=["model_name", "split", "class_label", "precision", "recall", "f1", "support"])

    if per_class_by_split["test"]:
        per_class_test_df = pd.DataFrame(per_class_by_split["test"]).sort_values(
            ["model_name", "class_label"],
            kind="mergesort",
        ).reset_index(drop=True)
    else:
        per_class_test_df = pd.DataFrame(columns=["model_name", "split", "class_label", "precision", "recall", "f1", "support"])

    per_class_val_path = metrics_dir / "per_class_metrics_validation.csv"
    per_class_test_path = metrics_dir / "per_class_metrics_test.csv"
    per_class_val_df.to_csv(per_class_val_path, index=False, encoding="utf-8-sig")
    per_class_test_df.to_csv(per_class_test_path, index=False, encoding="utf-8-sig")

    val_rows = overall_metrics_df.loc[overall_metrics_df["split"] == "validation"].copy()
    if val_rows.empty:
        raise RuntimeError("No validation metrics were generated.")
    best_val_row = val_rows.sort_values(
        ["macro_f1", "weighted_f1", "accuracy", "model_name"],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).iloc[0]

    best_model_name = str(best_val_row["model_name"])
    test_rows = overall_metrics_df.loc[overall_metrics_df["split"] == "test"].copy()
    best_model_test_row = test_rows.loc[test_rows["model_name"] == best_model_name]
    if best_model_test_row.empty:
        raise RuntimeError(f"Test metrics for best validation model '{best_model_name}' were not found.")
    best_model_test_row = best_model_test_row.iloc[0]

    metric_summary = {
        "overall_metrics_csv": str(overall_metrics_path),
        "per_class_metrics_validation_csv": str(per_class_val_path),
        "per_class_metrics_test_csv": str(per_class_test_path),
        "best_model_name": best_model_name,
        "best_validation_macro_f1": float(best_val_row["macro_f1"]),
        "best_test_macro_f1": float(best_model_test_row["macro_f1"]),
    }
    return metric_summary, model_summaries, trained_models


def determine_task_status(completed: bool, warnings_list: list[str]) -> str:
    """Map task outcome to completed/skipped/warning."""
    if not completed:
        return "skipped"
    return "warning" if warnings_list else "completed"


def build_task_summary_markdown(summary: dict[str, Any]) -> str:
    """Create a readable per-task markdown report."""
    lines: list[str] = []
    lines.append(f"# {summary['task_name']}")
    lines.append("")
    lines.append(f"- Task folder: `{summary['task_folder']}`")
    lines.append(f"- Target: `{summary['target_column']}`")
    lines.append(f"- Subset: {summary['subset_description']}")
    lines.append(f"- Purpose: {summary['purpose']}")
    lines.append(f"- Status: `{summary['status']}`")
    lines.append(f"- Windows used: {summary['windows_used']}")
    lines.append(f"- Files used: {summary['files_used']}")
    lines.append(f"- Number of classes: {summary['number_of_classes']}")

    if summary["status"] != "skipped":
        lines.append(f"- Models trained: {', '.join(summary['models_trained'])}")
        lines.append(
            f"- Best validation macro F1: {summary['best_validation_macro_f1']:.4f} ({summary['best_model_name']})"
        )
        lines.append(f"- Best test macro F1: {summary['best_test_macro_f1']:.4f}")

    if summary.get("filter_notes"):
        lines.append("")
        lines.append("## Filtering Notes")
        for note in summary["filter_notes"]:
            lines.append(f"- {note}")

    if summary.get("warnings"):
        lines.append("")
        lines.append("## Warnings")
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")

    if summary.get("skip_reason"):
        lines.append("")
        lines.append("## Skip Reason")
        lines.append(summary["skip_reason"])

    if summary.get("interpretation_note"):
        lines.append("")
        lines.append("## Interpretation")
        lines.append(summary["interpretation_note"])

    return "\n".join(lines)


def write_task_reports(task_summary: dict[str, Any], task_dirs: dict[str, Path]) -> None:
    """Write task summary JSON and markdown."""
    reports_dir = task_dirs["reports"]
    summary_json_path = reports_dir / "task_summary.json"
    summary_md_path = reports_dir / "task_summary.md"
    save_json(summary_json_path, task_summary)
    write_text(summary_md_path, build_task_summary_markdown(task_summary))


def run_task(
    joined_df: pd.DataFrame,
    feature_columns: list[str],
    config: TaskConfig,
    task_dirs: dict[str, Path],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run a single task end-to-end and return its summary."""
    logger.info("")
    logger.info("=== %s | %s ===", config.task_folder, config.task_name)

    warnings_list: list[str] = []
    task_df, prep_summary = prepare_task_dataframe(joined_df, config, logger)

    base_summary: dict[str, Any] = {
        "task_name": config.task_name,
        "task_folder": config.task_folder,
        "target_column": config.target_column,
        "subset_description": config.subset_description,
        "purpose": config.purpose,
        "filter_notes": prep_summary.get("filter_notes", []),
        "warnings": warnings_list,
        "windows_used": int(len(task_df)),
        "files_used": 0,
        "number_of_classes": 0,
        "models_trained": [],
        "best_model_name": None,
        "best_validation_macro_f1": None,
        "best_test_macro_f1": None,
        "status": "skipped",
        "skip_reason": None,
        "interpretation_note": None,
        "prep_summary": prep_summary,
    }

    if task_df.empty:
        base_summary["skip_reason"] = "no rows remained after task filtering and missing-value removal"
        write_task_reports(base_summary, task_dirs)
        logger.warning("Skipping %s: %s", config.task_folder, base_summary["skip_reason"])
        return base_summary

    file_df = build_file_level_table(task_df, config.target_column, logger)
    base_summary["files_used"] = int(len(file_df))
    base_summary["number_of_classes"] = int(file_df["target_label"].nunique())

    if base_summary["number_of_classes"] < config.minimum_classes:
        base_summary["skip_reason"] = (
            f"fewer than {config.minimum_classes} target classes remained after filtering "
            f"({base_summary['number_of_classes']} found)"
        )
        write_task_reports(base_summary, task_dirs)
        logger.warning("Skipping %s: %s", config.task_folder, base_summary["skip_reason"])
        return base_summary

    distribution_artifacts = save_pre_split_distributions(task_df, file_df, task_dirs)

    try:
        file_splits, split_summary = split_file_level_data(file_df, logger)
        window_splits = build_window_splits(task_df, file_splits)
        split_summary["window_counts"] = {
            split_name: int(len(frame)) for split_name, frame in window_splits.items()
        }
        export_file_splits, export_window_splits = finalize_split_frames(file_splits, window_splits)
        split_artifacts = save_split_tables(export_file_splits, export_window_splits, split_summary, task_dirs)
    except Exception as exc:
        base_summary["skip_reason"] = f"safe file-level splitting failed: {exc}"
        write_task_reports(base_summary, task_dirs)
        logger.warning("Skipping %s: %s", config.task_folder, base_summary["skip_reason"])
        return base_summary

    warnings_list.extend(split_summary.get("split_notes", []))
    if split_summary.get("rare_classes_train_only"):
        warnings_list.append(
            "Rare classes kept in train only: "
            + ", ".join(f"{label}={count}" for label, count in split_summary["rare_classes_train_only"].items())
        )

    try:
        metric_summary, model_summaries, trained_models = fit_and_evaluate_models(
            task_df=task_df,
            feature_columns=feature_columns,
            file_splits=file_splits,
            window_splits=window_splits,
            task_dirs=task_dirs,
            logger=logger,
        )
    except Exception as exc:
        base_summary["skip_reason"] = f"model training/evaluation failed: {exc}"
        write_task_reports(base_summary, task_dirs)
        logger.warning("Skipping %s: %s", config.task_folder, base_summary["skip_reason"])
        return base_summary

    base_summary.update(
        {
            "models_trained": trained_models,
            "best_model_name": metric_summary["best_model_name"],
            "best_validation_macro_f1": metric_summary["best_validation_macro_f1"],
            "best_test_macro_f1": metric_summary["best_test_macro_f1"],
            "status": determine_task_status(completed=True, warnings_list=warnings_list),
            "interpretation_note": (
                f"Macro F1 was used as the main model-selection metric. "
                f"The best validation model was {metric_summary['best_model_name']}."
            ),
            "distribution_artifacts": distribution_artifacts,
            "split_summary": split_summary,
            "split_artifacts": split_artifacts,
            "model_summaries": model_summaries,
            "metric_summary": metric_summary,
        }
    )

    write_task_reports(base_summary, task_dirs)
    logger.info(
        "Completed %s. Best validation macro F1: %.4f (%s). Best test macro F1: %.4f.",
        config.task_folder,
        base_summary["best_validation_macro_f1"],
        base_summary["best_model_name"],
        base_summary["best_test_macro_f1"],
    )
    return base_summary


def build_task_overview(tasks: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the requested one-row-per-task overview dataframe."""
    rows: list[dict[str, Any]] = []
    for task in tasks:
        rows.append(
            {
                "task_name": task["task_name"],
                "target": task["target_column"],
                "subset_description": task["subset_description"],
                "number_of_windows_used": task["windows_used"],
                "number_of_files_used": task["files_used"],
                "number_of_classes": task["number_of_classes"],
                "models_trained": ", ".join(task["models_trained"]) if task["models_trained"] else "",
                "best_validation_macro_f1": task["best_validation_macro_f1"],
                "best_test_macro_f1": task["best_test_macro_f1"],
                "best_model_name": task["best_model_name"],
                "status": task["status"],
            }
        )
    return pd.DataFrame(rows, columns=TASK_OVERVIEW_COLUMNS)


def find_top_task(tasks: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find the top-performing completed task by validation macro F1."""
    completed_tasks = [task for task in tasks if task.get("best_validation_macro_f1") is not None]
    if not completed_tasks:
        return None
    return sorted(
        completed_tasks,
        key=lambda row: (
            float(row["best_validation_macro_f1"]),
            float(row.get("best_test_macro_f1") or -1.0),
            row.get("best_model_name") or "",
        ),
        reverse=True,
    )[0]


def write_suite_report(summary: dict[str, Any], output_path: Path) -> None:
    """Write the top-level suite markdown report."""
    lines: list[str] = []
    lines.append("# Baseline Task Suite Summary")
    lines.append("")
    lines.append(f"- Generated at: {summary['generated_at']}")
    lines.append(f"- Features CSV: `{summary['config']['features_csv']}`")
    lines.append(f"- Manifest CSV: `{summary['config']['manifest_csv']}`")
    lines.append(f"- Output root: `{summary['suite_root']}`")
    lines.append(f"- Tasks attempted: {summary['tasks_attempted']}")
    lines.append(f"- Tasks completed: {summary['tasks_completed']}")
    lines.append(f"- Tasks skipped: {summary['tasks_skipped']}")
    lines.append(f"- XGBoost available: {summary['xgboost_available']}")
    if not summary["xgboost_available"] and summary["xgboost_import_error"]:
        lines.append(f"- XGBoost import error: {summary['xgboost_import_error']}")

    lines.append("")
    lines.append("## Task Outcomes")
    lines.append("")
    lines.append("| Task | Target | Status | Best Model | Validation Macro F1 | Test Macro F1 | Notes |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | --- |")

    for task in summary["tasks"]:
        notes = task.get("skip_reason") or "; ".join(task.get("warnings", [])) or task.get("interpretation_note", "")
        best_model = task.get("best_model_name") or "-"
        best_val = "-" if task.get("best_validation_macro_f1") is None else f"{task['best_validation_macro_f1']:.4f}"
        best_test = "-" if task.get("best_test_macro_f1") is None else f"{task['best_test_macro_f1']:.4f}"
        lines.append(
            f"| {task['task_folder']} | {task['target_column']} | {task['status']} | "
            f"{best_model} | {best_val} | {best_test} | {notes or '-'} |"
        )

    lines.append("")
    lines.append("## Brief Interpretation Notes")
    lines.append("")
    for task in summary["tasks"]:
        if task["status"] == "skipped":
            lines.append(f"- `{task['task_folder']}` was skipped because {task['skip_reason']}.")
        else:
            lines.append(
                f"- `{task['task_folder']}` completed with best validation macro F1 "
                f"{task['best_validation_macro_f1']:.4f} using `{task['best_model_name']}`."
            )

    write_text(output_path, "\n".join(lines))


def print_console_summary(summary: dict[str, Any]) -> None:
    """Print the requested concise end-of-run console summary."""
    top_task = summary.get("top_task")
    print("")
    print("Baseline task suite complete")
    print(f"Tasks attempted: {summary['tasks_attempted']}")
    print(f"Tasks completed: {summary['tasks_completed']}")
    print(f"Tasks skipped: {summary['tasks_skipped']}")
    print(f"Output root: {summary['suite_root']}")
    if top_task is None:
        print("Top validation result: none")
    else:
        print(
            "Top validation result: "
            f"{top_task['task_folder']} | {top_task['best_model_name']} | "
            f"macro F1={top_task['best_validation_macro_f1']:.4f}"
        )


def main() -> None:
    """Run the baseline task suite."""
    ensure_split_fractions()

    features_csv = Path(FEATURES_CSV)
    manifest_csv = Path(MANIFEST_CSV)
    output_root = Path(OUTPUT_ROOT)

    dirs = setup_output_structure(output_root)
    logger = setup_logger(dirs["logs"] / LOG_FILENAME)

    logger.info("Starting baseline task suite.")
    logger.info("Features CSV: %s", features_csv)
    logger.info("Manifest CSV: %s", manifest_csv)
    logger.info("Suite output root: %s", dirs["suite_root"])

    joined_df, features_df, manifest_df, feature_columns, join_summary = load_and_join_window_data(
        features_csv=features_csv,
        manifest_csv=manifest_csv,
        logger=logger,
    )

    shared_artifacts = save_shared_artifacts(
        joined_df=joined_df,
        features_df=features_df,
        manifest_df=manifest_df,
        feature_columns=feature_columns,
        shared_dir=dirs["shared"],
    )

    task_configs = build_task_configs()
    task_summaries: list[dict[str, Any]] = []

    for config in task_configs:
        task_summary = run_task(
            joined_df=joined_df,
            feature_columns=feature_columns,
            config=config,
            task_dirs=dirs["tasks"][config.task_folder],
            logger=logger,
        )
        task_summaries.append(task_summary)

    overview_df = build_task_overview(task_summaries)
    overview_path = dirs["shared"] / "task_suite_overview.csv"
    overview_df.to_csv(overview_path, index=False, encoding="utf-8-sig")

    tasks_completed = sum(task["status"] != "skipped" for task in task_summaries)
    tasks_skipped = sum(task["status"] == "skipped" for task in task_summaries)
    top_task = find_top_task(task_summaries)

    suite_summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "features_csv": str(features_csv),
            "manifest_csv": str(manifest_csv),
            "output_root": str(output_root),
            "train_fraction": TRAIN_FRACTION,
            "val_fraction": VAL_FRACTION,
            "test_fraction": TEST_FRACTION,
            "random_state": RANDOM_STATE,
        },
        "suite_root": str(dirs["suite_root"]),
        "joined_data": join_summary,
        "shared_artifacts": {
            **shared_artifacts,
            "task_suite_overview_csv": str(overview_path),
        },
        "tasks_attempted": len(task_configs),
        "tasks_completed": int(tasks_completed),
        "tasks_skipped": int(tasks_skipped),
        "xgboost_available": XGBOOST_AVAILABLE,
        "xgboost_import_error": XGBOOST_IMPORT_ERROR,
        "tasks": task_summaries,
        "top_task": top_task,
    }

    shared_summary_path = dirs["shared"] / "task_suite_summary.json"
    top_level_summary_path = dirs["suite_root"] / TOP_LEVEL_SUMMARY_JSON
    top_level_report_path = dirs["suite_root"] / TOP_LEVEL_SUMMARY_MD

    save_json(shared_summary_path, suite_summary)
    save_json(top_level_summary_path, suite_summary)
    write_suite_report(suite_summary, top_level_report_path)

    logger.info("Saved shared overview: %s", overview_path)
    logger.info("Saved shared summary JSON: %s", shared_summary_path)
    logger.info("Saved top-level summary JSON: %s", top_level_summary_path)
    logger.info("Saved top-level summary report: %s", top_level_report_path)
    logger.info("Baseline task suite completed.")

    print_console_summary(suite_summary)


if __name__ == "__main__":
    main()
