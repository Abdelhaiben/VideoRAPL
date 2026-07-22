#!/usr/bin/env python3
"""
Run the official deep-learning core benchmark suite on the raw window-sequence thesis dataset.

This script is the deep-learning stage that follows the baseline ML suite. It:
1. loads the raw 3D sequence windows and aligned manifest metadata,
2. defines the official thesis classification tasks,
3. reuses baseline file-level splits when available (otherwise creates safe new ones),
4. trains required sequence models on raw windows only,
5. evaluates them with publication-ready metrics/figures/reports, and
6. saves every artifact under a dedicated DL output root.

Notes
-----
- Only the active-phase raw windows are used.
- `terminated_early=True` is treated as an intentional design choice, not an error.
- File-level leakage is explicitly prevented.
- TensorFlow / Keras is preferred. If unavailable, PyTorch is used as a fallback.
"""

from __future__ import annotations

# VIDEORAPL_STATIC_HELP_GUARD
import sys
if any(argument in {'-h', '--help'} for argument in sys.argv[1:]):
    print('Run the canonical deep-learning benchmark suite using public windows and canonical splits; outputs go to 02_results/deep_learning.')
    raise SystemExit(0)

import copy
import json
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

try:
    import tensorflow as tf
    from tensorflow import keras

    TENSORFLOW_AVAILABLE = True
    TENSORFLOW_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment dependent
    tf = None
    keras = None
    TENSORFLOW_AVAILABLE = False
    TENSORFLOW_IMPORT_ERROR = str(exc)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment dependent
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(exc)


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
SEQUENCES_NPZ = DATA_ROOT / "processed" / "window_sequences.npz"
MANIFEST_CSV = DATA_ROOT / "processed" / "window_manifest.csv"
CHANNELS_JSON = DATA_ROOT / "processed" / "window_channel_names.json"
BASELINE_SUITE_ROOT = RESULTS_ROOT / "baseline"
OUTPUT_ROOT = RESULTS_ROOT / "deep_learning"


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

MAX_EPOCHS = 60
BATCH_SIZE = 128
EARLY_STOPPING_PATIENCE = 10
LEARNING_RATE = 1e-3

LOG_FILENAME = "dl_core_suite.log"
TOP_LEVEL_REPORT_MD = "dl_core_suite_report.md"
SHARED_SUMMARY_JSON = "dl_task_suite_summary.json"
SHARED_OVERVIEW_CSV = "dl_task_suite_overview.csv"

LOGS_DIRNAME = "logs"
SHARED_DIRNAME = "shared"
TASK_SUBDIRS = ["splits", "metrics", "figures", "models", "reports"]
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

REQUIRED_CHANNELS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
]

SPLIT_FILE_NAMES = {"train": "train", "val": "val", "test": "test"}
REPORT_SPLIT_NAMES = {"val": "validation", "test": "test"}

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
    """Configuration for one official DL task."""

    task_name: str
    task_folder: str
    target_column: str
    subset_description: str
    purpose: str
    filter_fn: Callable[[pd.DataFrame], TaskFilterResult]
    minimum_classes: int = 2


@dataclass(frozen=True)
class BackendInfo:
    """Chosen DL training backend."""

    name: str
    version: str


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
    """Write JSON with stable formatting."""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with a trailing newline."""
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def ensure_split_fractions() -> None:
    """Validate train/val/test fractions."""
    total = TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION
    if not np.isclose(total, 1.0):
        raise ValueError(
            f"Train/val/test fractions must sum to 1.0, got "
            f"{TRAIN_FRACTION} + {VAL_FRACTION} + {TEST_FRACTION} = {total}"
        )


def setup_output_structure(output_root: Path) -> dict[str, Any]:
    """Create the requested DL output directory structure."""
    output_root.mkdir(parents=True, exist_ok=True)

    logs_dir = output_root / LOGS_DIRNAME
    shared_dir = output_root / SHARED_DIRNAME
    logs_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    task_dirs: dict[str, dict[str, Path]] = {}
    for task_folder in TASK_FOLDER_NAMES:
        task_root = output_root / task_folder
        task_root.mkdir(parents=True, exist_ok=True)
        task_dirs[task_folder] = {"root": task_root}
        for subdir in TASK_SUBDIRS:
            subdir_path = task_root / subdir
            subdir_path.mkdir(parents=True, exist_ok=True)
            task_dirs[task_folder][subdir] = subdir_path

    return {
        "suite_root": output_root,
        "logs": logs_dir,
        "shared": shared_dir,
        "tasks": task_dirs,
    }


def setup_logger(log_path: Path) -> logging.Logger:
    """Create a readable file logger and concise stdout logger."""
    logger = logging.getLogger("dl-core-suite")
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
    """Normalize text values for robust string matching."""
    normalized = normalize_text_series(series)
    return normalized.str.lower()


def first_non_missing(series: pd.Series) -> Any:
    """Return the first non-missing, non-blank value from a series."""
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


def select_backend(logger: logging.Logger) -> BackendInfo:
    """Pick TensorFlow first, then PyTorch fallback."""
    if TENSORFLOW_AVAILABLE and tf is not None:
        backend = BackendInfo(name="tensorflow", version=str(tf.__version__))
        logger.info("Using TensorFlow backend: %s", backend.version)
        return backend
    if TORCH_AVAILABLE and torch is not None:
        logger.warning(
            "TensorFlow is unavailable; using PyTorch fallback. TensorFlow import error: %s",
            TENSORFLOW_IMPORT_ERROR,
        )
        backend = BackendInfo(name="pytorch", version=str(torch.__version__))
        logger.info("Using PyTorch backend: %s", backend.version)
        return backend

    raise ImportError(
        "Neither TensorFlow nor PyTorch is available. "
        f"TensorFlow error: {TENSORFLOW_IMPORT_ERROR}. "
        f"PyTorch error: {TORCH_IMPORT_ERROR}."
    )


def set_global_determinism(seed: int, backend: BackendInfo) -> None:
    """Set deterministic random seeds across libraries."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if backend.name == "tensorflow" and TENSORFLOW_AVAILABLE and tf is not None:
        tf.keras.utils.set_random_seed(seed)
        try:  # pragma: no cover - depends on TF build
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass

    if backend.name == "pytorch" and TORCH_AVAILABLE and torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:  # pragma: no cover - depends on backend support
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def load_sequence_dataset(
    sequences_npz: Path,
    manifest_csv: Path,
    channels_json: Path,
    logger: logging.Logger,
) -> tuple[np.ndarray, pd.DataFrame, list[str], dict[str, Any]]:
    """Load raw window sequences and aligned manifest metadata."""
    if not sequences_npz.exists():
        raise FileNotFoundError(f"Sequence archive not found: {sequences_npz}")
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")
    if not channels_json.exists():
        raise FileNotFoundError(f"Channel inventory JSON not found: {channels_json}")

    logger.info("Loading raw sequence archive: %s", sequences_npz)
    with np.load(sequences_npz, allow_pickle=False) as archive:
        archive_keys = archive.files
        if "X" in archive_keys:
            x = archive["X"]
            selected_key = "X"
        elif len(archive_keys) == 1:
            selected_key = archive_keys[0]
            x = archive[selected_key]
            logger.warning("Sequence archive key 'X' was not found; using the only array key '%s'.", selected_key)
        else:
            raise KeyError(
                f"Sequence archive must contain key 'X' or exactly one array, found keys: {archive_keys}"
            )
        x = np.asarray(x, dtype=np.float32)

    if x.ndim != 3:
        raise ValueError(f"Expected 3D raw sequence array, got shape {x.shape}")

    logger.info("Loading window manifest: %s", manifest_csv)
    manifest_df = pd.read_csv(manifest_csv, encoding="utf-8-sig", low_memory=False)
    require_columns(
        manifest_df,
        [WINDOW_INDEX_COLUMN, FILE_ID_COLUMN, RUN_ID_COLUMN],
        "window_manifest.csv",
    )

    logger.info("Loading channel inventory: %s", channels_json)
    with channels_json.open("r", encoding="utf-8") as handle:
        channel_names = json.load(handle)

    if not isinstance(channel_names, list) or not all(isinstance(item, str) for item in channel_names):
        raise ValueError("Channel inventory JSON must be a JSON list of strings.")

    missing_channels = [name for name in REQUIRED_CHANNELS if name not in channel_names]
    if missing_channels:
        raise ValueError(
            "The raw sequence dataset is missing required channels: "
            + ", ".join(missing_channels)
        )

    manifest_df[WINDOW_INDEX_COLUMN] = pd.to_numeric(
        manifest_df[WINDOW_INDEX_COLUMN], errors="raise"
    ).astype(np.int64)
    if manifest_df[WINDOW_INDEX_COLUMN].duplicated().any():
        raise ValueError(f"Manifest contains duplicate {WINDOW_INDEX_COLUMN} values.")

    manifest_df = manifest_df.sort_values(WINDOW_INDEX_COLUMN, kind="mergesort").reset_index(drop=True)
    expected_indices = np.arange(len(manifest_df), dtype=np.int64)
    actual_indices = manifest_df[WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)
    if len(manifest_df) != x.shape[0]:
        raise ValueError(
            f"Manifest / sequence row-count mismatch: {len(manifest_df):,} vs {x.shape[0]:,}"
        )
    if not np.array_equal(actual_indices, expected_indices):
        raise ValueError(
            f"Manifest {WINDOW_INDEX_COLUMN} values are not an exact 0..N-1 alignment for the sequence array."
        )

    selected_channel_indices = [channel_names.index(name) for name in REQUIRED_CHANNELS]
    x = x[:, :, selected_channel_indices]

    if x.shape[2] != len(REQUIRED_CHANNELS):
        raise ValueError(
            f"Expected {len(REQUIRED_CHANNELS)} selected channels after reordering, got {x.shape[2]}"
        )

    alignment_summary = {
        "sequence_key_used": selected_key,
        "n_windows": int(x.shape[0]),
        "window_length": int(x.shape[1]),
        "n_input_channels": int(x.shape[2]),
        "required_channels": REQUIRED_CHANNELS,
        "channel_names_from_json": channel_names,
        "selected_channel_indices": selected_channel_indices,
    }

    logger.info(
        "Loaded %s windows with shape (%s, %s) per window after selecting the required channel order.",
        f"{x.shape[0]:,}",
        x.shape[1],
        x.shape[2],
    )
    return x, manifest_df, channel_names, alignment_summary


def save_shared_artifacts(
    manifest_df: pd.DataFrame,
    alignment_summary: dict[str, Any],
    shared_dir: Path,
) -> dict[str, str]:
    """Save suite-wide artifacts shared across tasks."""
    channel_inventory_path = shared_dir / "channel_inventory.json"
    manifest_columns_path = shared_dir / "manifest_columns.csv"

    save_json(channel_inventory_path, alignment_summary)

    manifest_columns = pd.DataFrame(
        {
            "column_name": manifest_df.columns,
            "dtype": [str(manifest_df[column].dtype) for column in manifest_df.columns],
        }
    )
    manifest_columns.to_csv(manifest_columns_path, index=False, encoding="utf-8-sig")

    return {
        "channel_inventory_json": str(channel_inventory_path),
        "manifest_columns_csv": str(manifest_columns_path),
    }


def filter_workload_all(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 1: all rows with non-missing workload."""
    workload = normalize_text_series(manifest_df["workload"])
    mask = workload.notna()
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Used all rows with non-missing workload."]}


def filter_ffmpeg_task_type(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 2: FFmpeg-only task-type classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_text_series(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.notna()
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered dataset_branch == 'ffmpeg' and non-missing task_type."]}


def filter_ffmpeg_decode_codec(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 3: FFmpeg decode/decoding codec classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_for_match(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"decode", "decoding"})
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'decode', 'decoding'}."]}


def filter_ffmpeg_encode_codec(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 4: FFmpeg encode/encoding codec classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_for_match(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"encode", "encoding"})
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'encode', 'encoding'}."]}


def filter_ffmpeg_transcode_codec(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 5: FFmpeg transcode/transcoding target-codec classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_for_match(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"transcode", "transcoding"})
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'transcode', 'transcoding'}."]}


def filter_ffmpeg_resolution(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 6: FFmpeg-only resolution classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    mask = branch.eq("ffmpeg")
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered dataset_branch == 'ffmpeg'."]}


def filter_vlc_resolution(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 7: VLC-only resolution classification with robust workload matching."""
    workload = normalize_for_match(manifest_df["workload"])
    notes: list[str] = []

    if workload.eq("vlc_playback").any():
        mask = workload.eq("vlc_playback")
        notes.append("Matched exact workload 'vlc_playback'.")
    else:
        mask = workload.fillna("").str.contains("vlc", regex=False)
        notes.append("Exact workload 'vlc_playback' not found; used fallback workload match containing 'vlc'.")

    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": notes}


def filter_youtube_resolution(manifest_df: pd.DataFrame) -> TaskFilterResult:
    """Task 8: YouTube-only resolution classification with robust workload matching."""
    workload = normalize_for_match(manifest_df["workload"])
    notes: list[str] = []

    if workload.eq("youtube_video").any():
        mask = workload.eq("youtube_video")
        notes.append("Matched exact workload 'youtube_video'.")
    else:
        mask = workload.fillna("").str.contains("youtube", regex=False)
        notes.append("Exact workload 'youtube_video' not found; used fallback workload match containing 'youtube'.")

    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": notes}


def build_task_configs() -> list[TaskConfig]:
    """Define the official DL tasks in the required order."""
    return [
        TaskConfig(
            task_name="TASK 1: workload classification on all data",
            task_folder="task_workload_all",
            target_column="workload",
            subset_description="All rows with non-missing workload.",
            purpose="Main live-activity/workload identification task using raw sequence windows.",
            filter_fn=filter_workload_all,
        ),
        TaskConfig(
            task_name="TASK 2: FFmpeg task-type classification",
            task_folder="task_ffmpeg_task_type",
            target_column="task_type",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type is non-missing.",
            purpose="Distinguish decode vs encode vs transcode from raw sequence windows.",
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
            task_name="TASK 5: FFmpeg transcoding target codec classification",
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
            purpose="Determine whether raw windows encode resolution information in controlled FFmpeg runs.",
            filter_fn=filter_ffmpeg_resolution,
        ),
        TaskConfig(
            task_name="TASK 7: VLC-only resolution classification",
            task_folder="task_vlc_resolution",
            target_column="resolution",
            subset_description="Rows where workload corresponds to VLC playback.",
            purpose="Estimate VLC playback resolution from raw live-like playback windows.",
            filter_fn=filter_vlc_resolution,
        ),
        TaskConfig(
            task_name="TASK 8: YouTube-only resolution classification",
            task_folder="task_youtube_resolution",
            target_column="resolution",
            subset_description="Rows where workload corresponds to YouTube.",
            purpose="Estimate YouTube playback resolution from raw live-like streaming windows.",
            filter_fn=filter_youtube_resolution,
        ),
    ]


def prepare_task_dataframe(
    manifest_df: pd.DataFrame,
    config: TaskConfig,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply task filtering and normalize the target column."""
    if config.target_column not in manifest_df.columns:
        raise KeyError(f"Target column '{config.target_column}' is missing from the manifest.")
    if FILE_ID_COLUMN not in manifest_df.columns:
        raise KeyError(f"Required column '{FILE_ID_COLUMN}' is missing from the manifest.")

    filtered_df, filter_summary = config.filter_fn(manifest_df)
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
        RUN_ID_COLUMN,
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
    for column in [
        RUN_ID_COLUMN,
        "dataset_branch",
        "workload",
        "task_type",
        "input_codec",
        "output_codec",
        "resolution",
        "terminated_early",
    ]:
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

    file_df = file_df[
        [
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
            "window_count",
        ]
    ]
    return file_df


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
    ax.bar(plot_df["target_label"], plot_df[value_col], color="#2E6F95")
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
    """Save required class counts and class-distribution figures."""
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

    return {
        "class_counts_by_window_csv": str(class_window_path),
        "class_counts_by_file_csv": str(class_file_path),
        "class_distribution_by_window_png": str(figures_dir / "class_distribution_by_window.png"),
        "class_distribution_by_file_png": str(figures_dir / "class_distribution_by_file.png"),
    }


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
        raise ValueError("Training split contains fewer than 2 classes; models cannot be trained reliably.")

    split_summary = {
        "split_method": split_method,
        "split_notes": split_notes,
        "rare_classes_train_only": {str(label): int(count) for label, count in rare_classes.items()},
        "file_counts": {split_name: int(len(frame)) for split_name, frame in splits.items()},
        "window_counts": None,
        "reused_baseline_splits": False,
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
    """Add split labels and reduce split tables to the required columns."""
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


def baseline_split_files_exist(task_folder: str, baseline_root: Path) -> bool:
    """Check whether the baseline suite contains reusable split tables for a task."""
    split_dir = baseline_root / task_folder / "splits"
    expected_files = [split_dir / f"{short_name}_files.csv" for short_name in SPLIT_FILE_NAMES.values()]
    return all(path.exists() for path in expected_files)


def load_baseline_file_splits(
    config: TaskConfig,
    file_df: pd.DataFrame,
    baseline_root: Path,
    logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]] | None:
    """Load and validate baseline file splits for exact reuse when possible."""
    split_dir = baseline_root / config.task_folder / "splits"
    if not baseline_split_files_exist(config.task_folder, baseline_root):
        return None

    current_lookup = file_df.set_index(FILE_ID_COLUMN, drop=False)
    current_file_ids = set(current_lookup.index.astype(str))

    export_splits: dict[str, pd.DataFrame] = {}
    current_splits: dict[str, pd.DataFrame] = {}
    split_file_sets: dict[str, set[str]] = {}

    for split_name, short_name in SPLIT_FILE_NAMES.items():
        file_path = split_dir / f"{short_name}_files.csv"
        split_frame = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)
        require_columns(split_frame, [FILE_ID_COLUMN], str(file_path))
        split_frame[FILE_ID_COLUMN] = normalize_text_series(split_frame[FILE_ID_COLUMN])
        split_frame = split_frame.loc[split_frame[FILE_ID_COLUMN].notna()].copy()

        file_ids = split_frame[FILE_ID_COLUMN].astype(str).tolist()
        if len(file_ids) != len(set(file_ids)):
            logger.warning("Baseline split '%s' contains duplicate file IDs and will not be reused.", file_path)
            return None

        missing_ids = sorted(set(file_ids) - current_file_ids)
        if missing_ids:
            logger.warning(
                "Baseline split '%s' contains %s file IDs that are absent from the current task subset; creating new splits instead.",
                file_path,
                len(missing_ids),
            )
            return None

        if "target_label" in split_frame.columns:
            baseline_targets = split_frame.set_index(FILE_ID_COLUMN)["target_label"].astype(str)
            current_targets = current_lookup.loc[file_ids, "target_label"].astype(str)
            mismatch_mask = baseline_targets.loc[file_ids].to_numpy() != current_targets.to_numpy()
            if mismatch_mask.any():
                logger.warning(
                    "Baseline split '%s' does not match current target labels for this task; creating new splits instead.",
                    file_path,
                )
                return None

        export_splits[split_name] = split_frame.copy()
        current_splits[split_name] = current_lookup.loc[file_ids].reset_index(drop=True)
        split_file_sets[split_name] = set(file_ids)

    if split_file_sets["train"] & split_file_sets["val"]:
        logger.warning("Baseline train/val splits overlap; creating new splits instead.")
        return None
    if split_file_sets["train"] & split_file_sets["test"]:
        logger.warning("Baseline train/test splits overlap; creating new splits instead.")
        return None
    if split_file_sets["val"] & split_file_sets["test"]:
        logger.warning("Baseline val/test splits overlap; creating new splits instead.")
        return None

    validate_file_splits(current_splits)

    split_summary_path = split_dir / "split_summary.json"
    split_summary: dict[str, Any] = {}
    if split_summary_path.exists():
        with split_summary_path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            split_summary.update(loaded)

    split_summary.update(
        {
            "split_method": "reused_baseline_file_splits",
            "split_notes": split_summary.get("split_notes", []),
            "file_counts": {split_name: int(len(frame)) for split_name, frame in current_splits.items()},
            "window_counts": None,
            "reused_baseline_splits": True,
            "baseline_split_root": str(split_dir),
            "rare_classes_train_only": split_summary.get("rare_classes_train_only", {}),
        }
    )

    logger.info("Reusing baseline file-level split tables for %s.", config.task_folder)
    return current_splits, export_splits, split_summary


def save_split_tables(
    export_file_splits: dict[str, pd.DataFrame],
    export_window_splits: dict[str, pd.DataFrame],
    split_summary: dict[str, Any],
    task_dirs: dict[str, Path],
) -> dict[str, str]:
    """Save train/val/test split tables and split summary JSON."""
    splits_dir = task_dirs["splits"]
    artifacts: dict[str, str] = {}

    for split_name, short_name in SPLIT_FILE_NAMES.items():
        file_path = splits_dir / f"{short_name}_files.csv"
        window_path = splits_dir / f"{short_name}_windows.csv"
        export_file_splits[split_name].to_csv(file_path, index=False, encoding="utf-8-sig")
        export_window_splits[split_name].to_csv(window_path, index=False, encoding="utf-8-sig")
        artifacts[f"{split_name}_files_csv"] = str(file_path)
        artifacts[f"{split_name}_windows_csv"] = str(window_path)

    split_summary_path = splits_dir / "split_summary.json"
    save_json(split_summary_path, split_summary)
    artifacts["split_summary_json"] = str(split_summary_path)
    return artifacts


def get_or_create_splits(
    task_df: pd.DataFrame,
    file_df: pd.DataFrame,
    config: TaskConfig,
    baseline_root: Path,
    task_dirs: dict[str, Path],
    logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any], dict[str, str]]:
    """Reuse baseline file splits when possible, otherwise create new safe splits."""
    baseline_result = load_baseline_file_splits(config, file_df, baseline_root, logger)
    if baseline_result is not None:
        current_file_splits, export_file_splits, split_summary = baseline_result
    else:
        current_file_splits, split_summary = split_file_level_data(file_df, logger)
        export_file_splits, _ = finalize_split_frames(current_file_splits, build_window_splits(task_df, current_file_splits))

    window_splits = build_window_splits(task_df, current_file_splits)
    split_summary["window_counts"] = {
        split_name: int(len(frame)) for split_name, frame in window_splits.items()
    }

    if baseline_result is not None:
        _, export_window_splits = finalize_split_frames(current_file_splits, window_splits)
    else:
        export_file_splits, export_window_splits = finalize_split_frames(current_file_splits, window_splits)

    split_artifacts = save_split_tables(export_file_splits, export_window_splits, split_summary, task_dirs)
    return current_file_splits, window_splits, split_summary, split_artifacts


def compute_normalization_params(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise train-set-only normalization statistics."""
    means = x_train.mean(axis=(0, 1), dtype=np.float64)
    stds = x_train.std(axis=(0, 1), dtype=np.float64)
    stds = np.where(stds < 1e-8, 1.0, stds)
    return means.astype(np.float32), stds.astype(np.float32)


def apply_channel_normalization(x: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Apply channel-wise standardization to a 3D sequence tensor."""
    normalized = (x - means.reshape(1, 1, -1)) / stds.reshape(1, 1, -1)
    return normalized.astype(np.float32, copy=False)


def save_normalization_params(
    means: np.ndarray,
    stds: np.ndarray,
    metrics_dir: Path,
    train_shape: tuple[int, ...],
) -> str:
    """Save per-task normalization parameters."""
    path = metrics_dir / "normalization_params.json"
    payload = {
        "channels": REQUIRED_CHANNELS,
        "mean_by_channel": {channel: float(value) for channel, value in zip(REQUIRED_CHANNELS, means)},
        "std_by_channel": {channel: float(value) for channel, value in zip(REQUIRED_CHANNELS, stds)},
        "computed_from_train_shape": list(train_shape),
    }
    save_json(path, payload)
    return str(path)


def save_class_mapping(label_encoder: LabelEncoder, metrics_dir: Path) -> str:
    """Save per-task class label mapping."""
    path = metrics_dir / "class_mapping.json"
    classes = [str(label) for label in label_encoder.classes_.tolist()]
    payload = {
        "classes_in_order": classes,
        "label_to_index": {label: int(index) for index, label in enumerate(classes)},
        "index_to_label": {str(index): label for index, label in enumerate(classes)},
    }
    save_json(path, payload)
    return str(path)


def build_class_weights(y_train: np.ndarray) -> tuple[dict[int, float], np.ndarray]:
    """Compute class weights from training-window labels."""
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(label): float(weight) for label, weight in zip(classes, weights)}
    full_weights = np.ones(int(classes.max()) + 1, dtype=np.float32)
    for label, weight in class_weight_dict.items():
        full_weights[int(label)] = float(weight)
    return class_weight_dict, full_weights


def evaluate_predictions(
    y_true_labels: np.ndarray,
    y_pred_labels: np.ndarray,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, list[str], dict[str, Any], str]:
    """Compute overall metrics, per-class metrics, confusion matrix, and text reports."""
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


def pretty_model_name(model_name: str) -> str:
    """Format model IDs for display."""
    return {
        "1dcnn": "1D-CNN",
        "cnnlstm": "CNN-LSTM",
    }.get(model_name, model_name)


def save_confusion_matrix_figure(
    conf_mat: np.ndarray,
    class_labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Render and save a clear confusion-matrix figure using matplotlib only."""
    n_labels = max(1, len(class_labels))
    fig_size = max(7.0, min(16.0, 0.85 * n_labels))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    image = ax.imshow(conf_mat, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    annotate = n_labels <= 12
    threshold = conf_mat.max() / 2.0 if conf_mat.size else 0.0
    if annotate:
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


def save_training_curve(history: dict[str, list[float]], model_name: str, output_path: Path) -> None:
    """Save training/validation loss and accuracy curves."""
    epochs = np.arange(1, len(history.get("loss", [])) + 1, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history.get("loss", []), label="Train Loss", color="#1B4965", linewidth=2)
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#CA6702", linewidth=2)
    axes[0].set_title(f"{pretty_model_name(model_name)} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    accuracy_values = history.get("accuracy", [])
    val_accuracy_values = history.get("val_accuracy", [])
    axes[1].plot(epochs, accuracy_values, label="Train Accuracy", color="#0A9396", linewidth=2)
    if val_accuracy_values:
        axes[1].plot(epochs, val_accuracy_values, label="Val Accuracy", color="#AE2012", linewidth=2)
    axes[1].set_title(f"{pretty_model_name(model_name)} Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_tf_1dcnn(input_shape: tuple[int, int], num_classes: int) -> keras.Model:
    """Build the mandatory TensorFlow 1D-CNN model."""
    inputs = keras.Input(shape=input_shape, name="window_input")
    x = keras.layers.Conv1D(64, kernel_size=5, padding="same")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.MaxPooling1D(pool_size=2)(x)
    x = keras.layers.Conv1D(128, kernel_size=3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(0.30)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="model_1dcnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_tf_cnnlstm(input_shape: tuple[int, int], num_classes: int) -> keras.Model:
    """Build the mandatory TensorFlow CNN-LSTM model."""
    inputs = keras.Input(shape=input_shape, name="window_input")
    x = keras.layers.Conv1D(64, kernel_size=5, padding="same")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.MaxPooling1D(pool_size=2)(x)
    x = keras.layers.Bidirectional(keras.layers.LSTM(64, dropout=0.20))(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(0.35)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="model_cnnlstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class Torch1DCNN(nn.Module):
    """PyTorch fallback implementation of the mandatory 1D-CNN model."""

    def __init__(self, input_shape: tuple[int, int], num_classes: int) -> None:
        super().__init__()
        _, n_channels = input_shape
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.feature_extractor(x)
        return self.classifier(x)


class TorchCNNLSTM(nn.Module):
    """PyTorch fallback implementation of the mandatory CNN-LSTM model."""

    def __init__(self, input_shape: tuple[int, int], num_classes: int) -> None:
        super().__init__()
        _, n_channels = input_shape
        self.conv_block = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv_block(x)
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        return self.classifier(x)


def train_tensorflow_model(
    model_name: str,
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: dict[int, float],
    model_path: Path,
    best_weights_path: Path,
    history_path: Path,
    figure_path: Path,
) -> tuple[Any, dict[str, list[float]], dict[str, str]]:
    """Train one TensorFlow/Keras model with early stopping and checkpoints."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, EARLY_STOPPING_PATIENCE // 2),
            min_lr=1e-5,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=0,
        ),
    ]

    history_obj = model.fit(
        x=x_train,
        y=y_train,
        validation_data=(x_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0,
    )

    history = {
        "loss": [float(value) for value in history_obj.history.get("loss", [])],
        "val_loss": [float(value) for value in history_obj.history.get("val_loss", [])],
        "accuracy": [float(value) for value in history_obj.history.get("accuracy", [])],
        "val_accuracy": [float(value) for value in history_obj.history.get("val_accuracy", [])],
    }
    save_json(history_path, {"model_name": model_name, "history": history})
    save_training_curve(history, model_name, figure_path)
    model.save(model_path)

    artifacts = {
        "model_path": str(model_path),
        "best_weights_path": str(best_weights_path),
        "training_history_json": str(history_path),
        "training_curve_png": str(figure_path),
    }
    return model, history, artifacts


def predict_tensorflow_model(model: keras.Model, x_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict probabilities and class IDs with TensorFlow."""
    probabilities = model.predict(x_data, batch_size=BATCH_SIZE, verbose=0)
    predictions = probabilities.argmax(axis=1).astype(np.int64)
    return probabilities, predictions


def create_torch_model(model_name: str, input_shape: tuple[int, int], num_classes: int) -> nn.Module:
    """Instantiate the requested PyTorch fallback model."""
    if model_name == "1dcnn":
        return Torch1DCNN(input_shape=input_shape, num_classes=num_classes)
    if model_name == "cnnlstm":
        return TorchCNNLSTM(input_shape=input_shape, num_classes=num_classes)
    raise KeyError(f"Unsupported PyTorch model name: {model_name}")


def train_torch_model(
    model_name: str,
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_weight_vector: np.ndarray,
    model_path: Path,
    best_weights_path: Path,
    history_path: Path,
    figure_path: Path,
) -> tuple[tuple[nn.Module, torch.device], dict[str, list[float]], dict[str, str]]:
    """Train one PyTorch model with early stopping and best-checkpoint tracking."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(x_val.astype(np.float32)),
        torch.from_numpy(y_val.astype(np.int64)),
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    class_weight_tensor = torch.tensor(class_weight_vector, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(2, EARLY_STOPPING_PATIENCE // 2),
    )

    history: dict[str, list[float]] = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0

    for _epoch in range(MAX_EPOCHS):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * labels.size(0)
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_total += int(labels.size(0))

        train_loss = running_loss / max(1, running_total)
        train_accuracy = running_correct / max(1, running_total)

        model.eval()
        val_loss_total = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                logits = model(features)
                loss = criterion(logits, labels)
                val_loss_total += float(loss.item()) * labels.size(0)
                val_correct += int((logits.argmax(dim=1) == labels).sum().item())
                val_total += int(labels.size(0))

        val_loss = val_loss_total / max(1, val_total)
        val_accuracy = val_correct / max(1, val_total)
        scheduler.step(val_loss)

        history["loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["accuracy"].append(float(train_accuracy))
        history["val_accuracy"].append(float(val_accuracy))

        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": best_state,
                },
                best_weights_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        torch.save({"model_name": model_name, "state_dict": best_state}, best_weights_path)

    model.load_state_dict(best_state)
    torch.save(
        {
            "model_name": model_name,
            "state_dict": model.state_dict(),
        },
        model_path,
    )

    save_json(history_path, {"model_name": model_name, "history": history})
    save_training_curve(history, model_name, figure_path)

    artifacts = {
        "model_path": str(model_path),
        "best_weights_path": str(best_weights_path),
        "training_history_json": str(history_path),
        "training_curve_png": str(figure_path),
    }
    return (model, device), history, artifacts


def predict_torch_model(model_bundle: tuple[nn.Module, torch.device], x_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict probabilities and class IDs with PyTorch."""
    model, device = model_bundle
    dataset = TensorDataset(torch.from_numpy(x_data.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    probability_batches: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (features,) in loader:
            features = features.to(device)
            logits = model(features)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            probability_batches.append(probabilities)

    probabilities = np.vstack(probability_batches) if probability_batches else np.empty((0, 0), dtype=np.float32)
    predictions = probabilities.argmax(axis=1).astype(np.int64) if probabilities.size else np.empty((0,), dtype=np.int64)
    return probabilities, predictions


def build_model_specs(backend: BackendInfo, input_shape: tuple[int, int], num_classes: int) -> list[dict[str, Any]]:
    """Build the required DL model configurations."""
    if backend.name == "tensorflow":
        return [
            {"name": "1dcnn", "builder": lambda: build_tf_1dcnn(input_shape, num_classes)},
            {"name": "cnnlstm", "builder": lambda: build_tf_cnnlstm(input_shape, num_classes)},
        ]
    return [
        {"name": "1dcnn", "builder": lambda: create_torch_model("1dcnn", input_shape, num_classes)},
        {"name": "cnnlstm", "builder": lambda: create_torch_model("cnnlstm", input_shape, num_classes)},
    ]


def train_and_evaluate_models(
    x_sequences: np.ndarray,
    task_df: pd.DataFrame,
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    task_dirs: dict[str, Path],
    backend: BackendInfo,
    logger: logging.Logger,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Train the required DL models and save all task-level outputs."""
    metrics_dir = task_dirs["metrics"]
    figures_dir = task_dirs["figures"]
    models_dir = task_dirs["models"]
    reports_dir = task_dirs["reports"]

    train_indices = window_splits["train"][WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)
    val_indices = window_splits["val"][WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)
    test_indices = window_splits["test"][WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)

    x_train = x_sequences[train_indices].astype(np.float32, copy=False)
    x_val = x_sequences[val_indices].astype(np.float32, copy=False)
    x_test = x_sequences[test_indices].astype(np.float32, copy=False)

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

    normalization_means, normalization_stds = compute_normalization_params(x_train)
    x_train = apply_channel_normalization(x_train, normalization_means, normalization_stds)
    x_val = apply_channel_normalization(x_val, normalization_means, normalization_stds)
    x_test = apply_channel_normalization(x_test, normalization_means, normalization_stds)

    normalization_path = save_normalization_params(
        normalization_means,
        normalization_stds,
        metrics_dir=metrics_dir,
        train_shape=tuple(x_train.shape),
    )
    class_mapping_path = save_class_mapping(label_encoder, metrics_dir)
    class_weight_dict, class_weight_vector = build_class_weights(y_train)

    input_shape = (int(x_train.shape[1]), int(x_train.shape[2]))
    model_specs = build_model_specs(backend, input_shape=input_shape, num_classes=len(label_encoder.classes_))

    overall_rows: list[dict[str, Any]] = []
    per_class_by_split: dict[str, list[dict[str, Any]]] = {"val": [], "test": []}
    model_summaries: list[dict[str, Any]] = []
    trained_models: list[str] = []

    model_extension = ".keras" if backend.name == "tensorflow" else ".pt"

    for spec in model_specs:
        model_name = spec["name"]
        logger.info("Training model for %s: %s (%s)", task_dirs["root"].name, pretty_model_name(model_name), backend.name)

        model_path = models_dir / f"model_{model_name}{model_extension}"
        best_weights_path = models_dir / f"best_weights_{model_name}{model_extension}"
        history_path = reports_dir / f"training_history_{model_name}.json"
        training_curve_path = figures_dir / f"training_curve_{model_name}.png"

        if backend.name == "tensorflow":
            model = spec["builder"]()
            trained_model, history, train_artifacts = train_tensorflow_model(
                model_name=model_name,
                model=model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                class_weights=class_weight_dict,
                model_path=model_path,
                best_weights_path=best_weights_path,
                history_path=history_path,
                figure_path=training_curve_path,
            )
        else:
            model = spec["builder"]()
            trained_model, history, train_artifacts = train_torch_model(
                model_name=model_name,
                model=model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                class_weight_vector=class_weight_vector,
                model_path=model_path,
                best_weights_path=best_weights_path,
                history_path=history_path,
                figure_path=training_curve_path,
            )

        trained_models.append(model_name)
        model_summary: dict[str, Any] = {
            "model_name": model_name,
            "display_name": pretty_model_name(model_name),
            "backend": backend.name,
            "backend_version": backend.version,
            "status": "trained",
            **train_artifacts,
            "history_length": len(history.get("loss", [])),
            "splits": {},
        }

        for split_name, x_split, y_split_labels, y_split_encoded, split_frame in [
            ("val", x_val, y_val_labels, y_val, window_splits["val"]),
            ("test", x_test, y_test_labels, y_test, window_splits["test"]),
        ]:
            report_split_name = REPORT_SPLIT_NAMES[split_name]

            if backend.name == "tensorflow":
                _probabilities, y_pred_encoded = predict_tensorflow_model(trained_model, x_split)
            else:
                _probabilities, y_pred_encoded = predict_torch_model(trained_model, x_split)

            if len(y_pred_encoded) != len(y_split_encoded):
                raise ValueError(
                    f"Prediction length mismatch for model '{model_name}' on split '{report_split_name}'. "
                    f"Expected {len(y_split_encoded):,}, got {len(y_pred_encoded):,}."
                )

            y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)
            overall_metrics, per_class_df, conf_mat, conf_labels, report_dict, report_text = evaluate_predictions(
                y_true_labels=y_split_labels,
                y_pred_labels=y_pred_labels,
            )

            overall_rows.append(
                {
                    "model_name": model_name,
                    "backend": backend.name,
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
                title=f"{pretty_model_name(model_name)} {report_split_name.capitalize()} Confusion Matrix",
                output_path=conf_png_path,
            )

            model_summary["splits"][report_split_name] = {
                "metrics": overall_metrics,
                "classification_report_txt": str(report_path),
                "confusion_matrix_csv": str(conf_csv_path),
                "confusion_matrix_png": str(conf_png_path),
                "classification_report_json": report_dict,
            }

        model_val_metrics = model_summary["splits"]["validation"]["metrics"]
        model_test_metrics = model_summary["splits"]["test"]["metrics"]
        logger.info(
            "Finished model %s for %s. Validation macro F1: %.4f | Test macro F1: %.4f",
            pretty_model_name(model_name),
            task_dirs["root"].name,
            model_val_metrics["macro_f1"],
            model_test_metrics["macro_f1"],
        )
        model_summaries.append(model_summary)

    if not trained_models:
        raise RuntimeError("No deep-learning models were successfully trained for this task.")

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
        "backend": backend.name,
        "backend_version": backend.version,
        "overall_metrics_csv": str(overall_metrics_path),
        "per_class_metrics_validation_csv": str(per_class_val_path),
        "per_class_metrics_test_csv": str(per_class_test_path),
        "normalization_params_json": normalization_path,
        "class_mapping_json": class_mapping_path,
        "best_model_name": best_model_name,
        "best_validation_macro_f1": float(best_val_row["macro_f1"]),
        "best_test_macro_f1": float(best_model_test_row["macro_f1"]),
    }
    return metric_summary, model_summaries, trained_models


def determine_task_status(completed: bool, warnings_list: list[str]) -> str:
    """Map task outcome to completed / warning / skipped."""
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
        lines.append(f"- Backend: `{summary['backend']}` ({summary['backend_version']})")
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
    x_sequences: np.ndarray,
    manifest_df: pd.DataFrame,
    config: TaskConfig,
    task_dirs: dict[str, Path],
    baseline_root: Path,
    backend: BackendInfo,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run one task end-to-end and return its summary."""
    logger.info("")
    logger.info("=== %s | %s ===", config.task_folder, config.task_name)

    warnings_list: list[str] = []
    task_df, prep_summary = prepare_task_dataframe(manifest_df, config, logger)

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
        "backend": backend.name,
        "backend_version": backend.version,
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

    logger.info(
        "Task %s uses %s windows across %s files and %s classes.",
        config.task_folder,
        f"{base_summary['windows_used']:,}",
        f"{base_summary['files_used']:,}",
        base_summary["number_of_classes"],
    )
    logger.info(
        "Class counts by file for %s: %s",
        config.task_folder,
        file_df["target_label"].value_counts().sort_index().to_dict(),
    )
    logger.info(
        "Class counts by window for %s: %s",
        config.task_folder,
        task_df["target_label"].value_counts().sort_index().to_dict(),
    )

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
        file_splits, window_splits, split_summary, split_artifacts = get_or_create_splits(
            task_df=task_df,
            file_df=file_df,
            config=config,
            baseline_root=baseline_root,
            task_dirs=task_dirs,
            logger=logger,
        )
    except Exception as exc:
        base_summary["skip_reason"] = f"safe file-level splitting failed: {exc}"
        write_task_reports(base_summary, task_dirs)
        logger.warning("Skipping %s: %s", config.task_folder, base_summary["skip_reason"])
        return base_summary

    logger.info(
        "Split method for %s: %s | reused baseline splits: %s | file counts: %s | window counts: %s",
        config.task_folder,
        split_summary.get("split_method"),
        split_summary.get("reused_baseline_splits"),
        split_summary.get("file_counts"),
        split_summary.get("window_counts"),
    )

    warnings_list.extend(split_summary.get("split_notes", []))
    if split_summary.get("rare_classes_train_only"):
        warnings_list.append(
            "Rare classes kept in train only: "
            + ", ".join(f"{label}={count}" for label, count in split_summary["rare_classes_train_only"].items())
        )
    if split_summary.get("reused_baseline_splits"):
        logger.info("Baseline split files were reused exactly for %s.", config.task_folder)

    try:
        metric_summary, model_summaries, trained_models = train_and_evaluate_models(
            x_sequences=x_sequences,
            task_df=task_df,
            file_splits=file_splits,
            window_splits=window_splits,
            task_dirs=task_dirs,
            backend=backend,
            logger=logger,
        )
    except Exception as exc:
        base_summary["skip_reason"] = f"model training/evaluation failed: {exc}"
        write_task_reports(base_summary, task_dirs)
        logger.warning("Skipping %s: %s", config.task_folder, base_summary["skip_reason"])
        return base_summary

    base_summary.update(
        {
            "backend": metric_summary["backend"],
            "backend_version": metric_summary["backend_version"],
            "models_trained": trained_models,
            "best_model_name": metric_summary["best_model_name"],
            "best_validation_macro_f1": metric_summary["best_validation_macro_f1"],
            "best_test_macro_f1": metric_summary["best_test_macro_f1"],
            "status": determine_task_status(completed=True, warnings_list=warnings_list),
            "interpretation_note": (
                "Macro F1 was used as the main model-selection metric. "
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
    """Build the requested one-row-per-task suite overview."""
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
    """Write the requested top-level suite markdown report."""
    lines: list[str] = []
    lines.append("# DL Core Suite Summary")
    lines.append("")
    lines.append(f"- Generated at: {summary['generated_at']}")
    lines.append(f"- Sequence archive: `{summary['config']['sequences_npz']}`")
    lines.append(f"- Manifest CSV: `{summary['config']['manifest_csv']}`")
    lines.append(f"- Channel inventory JSON: `{summary['config']['channels_json']}`")
    lines.append(f"- Baseline suite root: `{summary['config']['baseline_suite_root']}`")
    lines.append(f"- Output root: `{summary['suite_root']}`")
    lines.append(f"- Preferred backend: TensorFlow/Keras, fallback to PyTorch if needed")
    lines.append(f"- Actual backend: `{summary['backend']['name']}` ({summary['backend']['version']})")
    lines.append(f"- Tasks attempted: {summary['tasks_attempted']}")
    lines.append(f"- Tasks completed: {summary['tasks_completed']}")
    lines.append(f"- Tasks skipped: {summary['tasks_skipped']}")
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
    """Print the requested concise end-of-run summary."""
    top_task = summary.get("top_task")
    print("")
    print("DL core suite complete")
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
    """Run the deep-learning core thesis benchmark suite."""
    ensure_split_fractions()

    sequences_npz = Path(SEQUENCES_NPZ)
    manifest_csv = Path(MANIFEST_CSV)
    channels_json = Path(CHANNELS_JSON)
    baseline_root = Path(BASELINE_SUITE_ROOT)
    output_root = Path(OUTPUT_ROOT)

    dirs = setup_output_structure(output_root)
    logger = setup_logger(dirs["logs"] / LOG_FILENAME)

    logger.info("Starting DL core suite.")
    logger.info("Sequence archive: %s", sequences_npz)
    logger.info("Manifest CSV: %s", manifest_csv)
    logger.info("Channels JSON: %s", channels_json)
    logger.info("Baseline suite root: %s", baseline_root)
    logger.info("Suite output root: %s", dirs["suite_root"])

    backend = select_backend(logger)
    set_global_determinism(RANDOM_STATE, backend)

    x_sequences, manifest_df, _channel_names, alignment_summary = load_sequence_dataset(
        sequences_npz=sequences_npz,
        manifest_csv=manifest_csv,
        channels_json=channels_json,
        logger=logger,
    )
    shared_artifacts = save_shared_artifacts(
        manifest_df=manifest_df,
        alignment_summary=alignment_summary,
        shared_dir=dirs["shared"],
    )

    task_configs = build_task_configs()
    task_summaries: list[dict[str, Any]] = []

    for config in task_configs:
        task_summary = run_task(
            x_sequences=x_sequences,
            manifest_df=manifest_df,
            config=config,
            task_dirs=dirs["tasks"][config.task_folder],
            baseline_root=baseline_root,
            backend=backend,
            logger=logger,
        )
        task_summaries.append(task_summary)

    overview_df = build_task_overview(task_summaries)
    overview_path = dirs["shared"] / SHARED_OVERVIEW_CSV
    overview_df.to_csv(overview_path, index=False, encoding="utf-8-sig")

    tasks_completed = sum(task["status"] != "skipped" for task in task_summaries)
    tasks_skipped = sum(task["status"] == "skipped" for task in task_summaries)
    top_task = find_top_task(task_summaries)

    suite_summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "sequences_npz": str(sequences_npz),
            "manifest_csv": str(manifest_csv),
            "channels_json": str(channels_json),
            "baseline_suite_root": str(baseline_root),
            "output_root": str(output_root),
            "required_channels": REQUIRED_CHANNELS,
            "train_fraction": TRAIN_FRACTION,
            "val_fraction": VAL_FRACTION,
            "test_fraction": TEST_FRACTION,
            "random_state": RANDOM_STATE,
            "epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        },
        "backend": {"name": backend.name, "version": backend.version},
        "suite_root": str(dirs["suite_root"]),
        "data_alignment": alignment_summary,
        "shared_artifacts": {
            **shared_artifacts,
            "dl_task_suite_overview_csv": str(overview_path),
        },
        "tasks_attempted": len(task_configs),
        "tasks_completed": int(tasks_completed),
        "tasks_skipped": int(tasks_skipped),
        "tasks": task_summaries,
        "top_task": top_task,
    }

    shared_summary_path = dirs["shared"] / SHARED_SUMMARY_JSON
    top_level_report_path = dirs["suite_root"] / TOP_LEVEL_REPORT_MD

    save_json(shared_summary_path, suite_summary)
    write_suite_report(suite_summary, top_level_report_path)

    logger.info("Saved shared overview: %s", overview_path)
    logger.info("Saved shared summary JSON: %s", shared_summary_path)
    logger.info("Saved top-level summary report: %s", top_level_report_path)
    logger.info("DL core suite completed.")

    print_console_summary(suite_summary)


if __name__ == "__main__":
    main()
