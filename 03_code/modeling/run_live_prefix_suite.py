#!/usr/bin/env python3
"""Run the official early/live inference DL suite on the raw thesis window dataset."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
DL_CORE_ROOT = RESULTS_ROOT / "deep_learning"
BASELINE_SUITE_ROOT = RESULTS_ROOT / "baseline"
OUTPUT_ROOT = RESULTS_ROOT / "live_prefix"


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
WINDOW_INDEX_COLUMN = "window_dataset_index"
WINDOW_ID_COLUMN = "window_id"
FILE_ID_COLUMN = "trace_id"
RUN_ID_COLUMN = "trace_id"

LOG_FILENAME = "dl_live_prefix_suite.log"
TOP_LEVEL_REPORT_MD = "dl_live_prefix_suite_report.md"
SHARED_OVERVIEW_CSV = "live_prefix_task_overview.csv"
SHARED_SUMMARY_JSON = "live_prefix_task_summary.json"
SHARED_MASTER_METRICS_CSV = "live_prefix_master_metrics.csv"
FEATURE_MODE_COMPARISON_CSV = "feature_mode_comparison.csv"
FEATURE_MODE_COMPARISON_JSON = "feature_mode_comparison.json"

LOGS_DIRNAME = "logs"
SHARED_DIRNAME = "shared"
PREFIX_SUBDIRS = ["splits", "metrics", "figures", "models", "reports"]

WINDOW_BUILD_SUMMARY_FILENAME = "window_build_summary.json"
DL_OVERVIEW_FILENAME = "dl_task_suite_overview.csv"
PREFIX_REQUESTS = [
    (1.0, "prefix_1s"),
    (2.0, "prefix_2s"),
    (3.0, "prefix_3s"),
    (5.0, "prefix_5s"),
]

FULL7_CHANNELS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
]
ATTACKER4_CHANNELS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
]

TASK_OVERVIEW_COLUMNS = [
    "task_name",
    "task_group",
    "target",
    "feature_mode",
    "chosen_model_name",
    "number_of_classes",
    "number_of_files_used",
    "number_of_windows_used",
    "best_prefix_by_test_macro_f1",
    "best_prefix_test_macro_f1",
    "full_window_5s_test_macro_f1",
    "earliest_prefix_90pct_of_full",
    "earliest_prefix_above_twice_random_accuracy",
    "status",
]

FEATURE_MODE_COMPARISON_COLUMNS = [
    "task_name",
    "task_group",
    "prefix_seconds",
    "chosen_model_name",
    "full7_test_accuracy",
    "full7_test_macro_f1",
    "attacker4_test_accuracy",
    "attacker4_test_macro_f1",
    "accuracy_gap_full7_minus_attacker4",
    "macro_f1_gap_full7_minus_attacker4",
    "attacker4_accuracy_exceeds_twice_random",
    "attacker4_macro_f1_vs_full7_ratio",
    "strongest_attacker4_prefix",
    "strongest_attacker4_test_macro_f1",
    "earliest_attacker4_prefix_above_twice_random_accuracy",
    "earliest_full7_prefix_above_twice_random_accuracy",
]

BASELINE_VIDEO_MAPPING_FILENAME = "binary_label_mapping.json"


@dataclass(frozen=True)
class FeatureMode:
    """Feature mode definition for the privacy-risk comparison."""

    name: str
    folder_name: str
    channels: list[str]
    description: str


@dataclass(frozen=True)
class TaskConfig:
    """Configuration for one live-prefix task."""

    task_name: str
    task_folder: str
    target_column: str
    subset_description: str
    purpose: str
    task_group: str
    filter_fn: Callable[[pd.DataFrame], tuple[pd.DataFrame, dict[str, Any]]]
    dl_core_task_name: str | None
    minimum_classes: int = 2
    limited_data_note: str | None = None


@dataclass(frozen=True)
class PrefixPlan:
    """Safe sample-count plan for a requested prefix length."""

    requested_seconds: float
    folder_name: str
    requested_samples: int
    prefix_samples: int
    effective_seconds: float
    was_clipped: bool


def load_core_module() -> Any:
    """Load the validated core DL suite so this script can reuse its helpers."""
    core_path = Path(__file__).resolve().parent / "run_deep_learning_suite.py"
    if not core_path.exists():
        raise FileNotFoundError(f"Expected core DL suite at {core_path}")
    spec = importlib.util.spec_from_file_location("dl_core_suite_module", core_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec for {core_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CORE = load_core_module()

save_json = CORE.save_json
write_text = CORE.write_text
require_columns = CORE.require_columns
normalize_text_series = CORE.normalize_text_series
normalize_for_match = CORE.normalize_for_match
ensure_split_fractions = CORE.ensure_split_fractions
select_backend = CORE.select_backend
set_global_determinism = CORE.set_global_determinism
load_sequence_dataset = CORE.load_sequence_dataset
build_file_level_table = CORE.build_file_level_table
save_pre_split_distributions = CORE.save_pre_split_distributions
split_file_level_data = CORE.split_file_level_data
build_window_splits = CORE.build_window_splits
finalize_split_frames = CORE.finalize_split_frames
validate_file_splits = CORE.validate_file_splits
compute_normalization_params = CORE.compute_normalization_params
apply_channel_normalization = CORE.apply_channel_normalization
build_class_weights = CORE.build_class_weights
evaluate_predictions = CORE.evaluate_predictions
pretty_model_name = CORE.pretty_model_name
save_confusion_matrix_figure = CORE.save_confusion_matrix_figure
build_tf_1dcnn = CORE.build_tf_1dcnn
build_tf_cnnlstm = CORE.build_tf_cnnlstm
train_tensorflow_model = CORE.train_tensorflow_model
predict_tensorflow_model = CORE.predict_tensorflow_model
create_torch_model = CORE.create_torch_model
train_torch_model = CORE.train_torch_model
predict_torch_model = CORE.predict_torch_model
LabelEncoder = CORE.LabelEncoder


def build_feature_modes() -> list[FeatureMode]:
    """Return the two required privacy-risk feature modes."""
    return [
        FeatureMode(
            name="full7",
            folder_name="mode_full7",
            channels=FULL7_CHANNELS,
            description="Practical monitoring mode using all 7 channels.",
        ),
        FeatureMode(
            name="attacker4",
            folder_name="mode_attacker4",
            channels=ATTACKER4_CHANNELS,
            description="Cleaner attacker / RAPL-only mode using the 4 power channels only.",
        ),
    ]


FEATURE_MODES = build_feature_modes()


def setup_logger(log_path: Path) -> logging.Logger:
    """Create a readable file logger and concise stdout logger."""
    logger = logging.getLogger("dl-live-prefix-suite")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream_handler)
    return logger


def build_task_configs() -> list[TaskConfig]:
    """Define the official Objective-3 live-prefix tasks in the required order."""
    return [
        TaskConfig(
            task_name="TASK 1: binary video-vs-baseline classification",
            task_folder="task_video_vs_baseline",
            target_column="binary_video_vs_baseline",
            subset_description="Binary mapping where class 0 is baseline / non-video and class 1 is video-related workload.",
            purpose="Primary privacy-risk task: can an ongoing trace reveal whether activity is video-related at all?",
            task_group="primary",
            filter_fn=build_video_vs_baseline_task,
            dl_core_task_name=None,
        ),
        TaskConfig(
            task_name="TASK 2: workload classification on all data",
            task_folder="task_workload_all",
            target_column="workload",
            subset_description="All rows with non-missing workload.",
            purpose="Primary early/live workload inference.",
            task_group="primary",
            filter_fn=filter_workload_all,
            dl_core_task_name="TASK 1: workload classification on all data",
        ),
        TaskConfig(
            task_name="TASK 3: FFmpeg task-type classification",
            task_folder="task_ffmpeg_task_type",
            target_column="task_type",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type is non-missing.",
            purpose="Primary early/live FFmpeg task-type inference.",
            task_group="primary",
            filter_fn=filter_ffmpeg_task_type,
            dl_core_task_name="TASK 2: FFmpeg task-type classification",
        ),
        TaskConfig(
            task_name="TASK 4: FFmpeg decoding codec classification",
            task_folder="task_ffmpeg_decode_codec",
            target_column="input_codec",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type corresponds to decode/decoding.",
            purpose="Primary early/live decoding-codec inference.",
            task_group="primary",
            filter_fn=filter_ffmpeg_decode_codec,
            dl_core_task_name="TASK 3: FFmpeg decoding codec classification",
        ),
        TaskConfig(
            task_name="TASK 5: FFmpeg resolution classification",
            task_folder="task_ffmpeg_resolution",
            target_column="resolution",
            subset_description="Rows where dataset_branch == 'ffmpeg'.",
            purpose="Primary early/live FFmpeg resolution inference.",
            task_group="primary",
            filter_fn=filter_ffmpeg_resolution,
            dl_core_task_name="TASK 6: FFmpeg resolution classification",
        ),
        TaskConfig(
            task_name="TASK 6: VLC-only resolution classification",
            task_folder="task_vlc_resolution",
            target_column="resolution",
            subset_description="Rows where workload corresponds to VLC playback.",
            purpose="Primary early/live VLC resolution inference.",
            task_group="primary",
            filter_fn=filter_vlc_resolution,
            dl_core_task_name="TASK 7: VLC-only resolution classification",
        ),
        TaskConfig(
            task_name="TASK 7: FFmpeg encoding codec classification",
            task_folder="task_ffmpeg_encode_codec",
            target_column="output_codec",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type corresponds to encode/encoding.",
            purpose="Secondary early/live encoding-codec inference.",
            task_group="secondary",
            filter_fn=filter_ffmpeg_encode_codec,
            dl_core_task_name="TASK 4: FFmpeg encoding codec classification",
        ),
        TaskConfig(
            task_name="TASK 8: FFmpeg transcoding target codec classification",
            task_folder="task_ffmpeg_transcode_target",
            target_column="output_codec",
            subset_description="Rows where dataset_branch == 'ffmpeg' and task_type corresponds to transcode/transcoding.",
            purpose="Secondary early/live transcoding-target inference.",
            task_group="secondary",
            filter_fn=filter_ffmpeg_transcode_codec,
            dl_core_task_name="TASK 5: FFmpeg transcoding target codec classification",
        ),
        TaskConfig(
            task_name="TASK 9: YouTube-only resolution classification",
            task_folder="task_youtube_resolution",
            target_column="resolution",
            subset_description="Rows where workload corresponds to YouTube.",
            purpose="Exploratory early/live YouTube resolution inference.",
            task_group="exploratory",
            filter_fn=filter_youtube_resolution,
            dl_core_task_name="TASK 8: YouTube-only resolution classification",
            limited_data_note="Exploratory limited-data analysis only; interpret cautiously.",
        ),
    ]


def setup_output_structure(output_root: Path) -> dict[str, Any]:
    """Create the requested DL_LivePrefix output tree."""
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / LOGS_DIRNAME
    shared_dir = output_root / SHARED_DIRNAME
    logs_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    modes: dict[str, Any] = {}
    for mode in FEATURE_MODES:
        mode_root = output_root / mode.folder_name
        mode_root.mkdir(parents=True, exist_ok=True)
        task_dirs: dict[str, Any] = {}
        for config in build_task_configs():
            task_root = mode_root / config.task_folder
            task_root.mkdir(parents=True, exist_ok=True)
            prefix_dirs: dict[str, Any] = {}
            for _, folder_name in PREFIX_REQUESTS:
                prefix_root = task_root / folder_name
                prefix_root.mkdir(parents=True, exist_ok=True)
                prefix_dirs[folder_name] = {"root": prefix_root}
                for subdir in PREFIX_SUBDIRS:
                    subdir_path = prefix_root / subdir
                    subdir_path.mkdir(parents=True, exist_ok=True)
                    prefix_dirs[folder_name][subdir] = subdir_path
            task_dirs[config.task_folder] = {"root": task_root, "prefixes": prefix_dirs}
        modes[mode.name] = {"root": mode_root, "tasks": task_dirs}

    return {"suite_root": output_root, "logs": logs_dir, "shared": shared_dir, "modes": modes}


def infer_sampling_metadata(manifest_df: pd.DataFrame, x_sequences: np.ndarray) -> dict[str, Any]:
    """Infer sample rate and effective window length from saved metadata and/or manifest timing."""
    summary_path = Path(MANIFEST_CSV).with_name(WINDOW_BUILD_SUMMARY_FILENAME)
    summary_payload: dict[str, Any] = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            summary_payload = loaded

    sample_rate_hz = summary_payload.get("inferred_sampling_rate_hz")
    source = "window_build_summary.inferred_sampling_rate_hz" if sample_rate_hz else None
    if sample_rate_hz is not None:
        sample_rate_hz = float(sample_rate_hz)

    if (not sample_rate_hz) and {"n_samples_in_window", "window_duration_s"}.issubset(manifest_df.columns):
        n_samples = pd.to_numeric(manifest_df["n_samples_in_window"], errors="coerce")
        duration = pd.to_numeric(manifest_df["window_duration_s"], errors="coerce")
        valid = n_samples.gt(1) & duration.gt(0)
        if valid.any():
            median_dt = float(np.nanmedian((duration.loc[valid] / (n_samples.loc[valid] - 1)).to_numpy()))
            if np.isfinite(median_dt) and median_dt > 0:
                sample_rate_hz = 1.0 / median_dt
                source = "manifest.window_duration_s"

    if not sample_rate_hz:
        raise ValueError("Unable to infer sampling rate from saved metadata or manifest timing columns.")

    return {
        "sample_rate_hz": float(sample_rate_hz),
        "sample_rate_source": source,
        "sequence_length_samples": int(x_sequences.shape[1]),
        "effective_window_seconds": float(x_sequences.shape[1]) / float(sample_rate_hz),
        "window_build_summary_path": str(summary_path) if summary_path.exists() else None,
    }


def build_prefix_plans(sampling_info: dict[str, Any], logger: logging.Logger) -> list[PrefixPlan]:
    """Convert requested prefix lengths into safe sample counts."""
    sample_rate_hz = float(sampling_info["sample_rate_hz"])
    full_samples = int(sampling_info["sequence_length_samples"])
    plans: list[PrefixPlan] = []
    for requested_seconds, folder_name in PREFIX_REQUESTS:
        requested_samples = max(1, int(np.rint(requested_seconds * sample_rate_hz)))
        prefix_samples = min(requested_samples, full_samples)
        effective_seconds = float(prefix_samples) / sample_rate_hz
        was_clipped = prefix_samples < requested_samples
        if was_clipped:
            logger.warning(
                "Requested %.1fs prefix for %s exceeds the available %.4fs window length; using the full available window instead.",
                requested_seconds,
                folder_name,
                effective_seconds,
            )
        plans.append(
            PrefixPlan(
                requested_seconds=requested_seconds,
                folder_name=folder_name,
                requested_samples=requested_samples,
                prefix_samples=prefix_samples,
                effective_seconds=effective_seconds,
                was_clipped=was_clipped,
            )
        )
    return plans


def save_shared_context(
    shared_dir: Path,
    manifest_df: pd.DataFrame,
    raw_channel_inventory: list[str],
    alignment_summary: dict[str, Any],
    sampling_info: dict[str, Any],
) -> None:
    """Save suite-wide context files in OUTPUT_ROOT/shared."""
    manifest_columns = pd.DataFrame(
        {
            "column_name": manifest_df.columns,
            "dtype": [str(manifest_df[column].dtype) for column in manifest_df.columns],
        }
    )
    manifest_columns.to_csv(shared_dir / "manifest_columns.csv", index=False, encoding="utf-8-sig")

    channel_payload = {
        "raw_channel_names_from_json": raw_channel_inventory,
        "alignment_summary": alignment_summary,
        "sampling": sampling_info,
        "feature_modes": [
            {
                "feature_mode": mode.name,
                "folder_name": mode.folder_name,
                "description": mode.description,
                "channels": mode.channels,
                "selected_indices_in_loaded_array": [FULL7_CHANNELS.index(channel) for channel in mode.channels],
                "selected_indices_in_raw_inventory": [raw_channel_inventory.index(channel) for channel in mode.channels],
            }
            for mode in FEATURE_MODES
        ],
    }
    save_json(shared_dir / "channel_inventory.json", channel_payload)


def load_model_preferences(dl_core_root: Path) -> dict[str, str]:
    """Load best-model selections from the DL_Core overview CSV when available."""
    path = dl_core_root / SHARED_DIRNAME / DL_OVERVIEW_FILENAME
    if not path.exists():
        return {}
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if not {"task_name", "best_model_name"}.issubset(frame.columns):
        return {}
    return {
        str(row["task_name"]).strip(): str(row["best_model_name"]).strip().lower()
        for _, row in frame.iterrows()
        if str(row.get("best_model_name", "")).strip().lower() in {"1dcnn", "cnnlstm"}
    }


def choose_model_name(config: TaskConfig, preferences: dict[str, str]) -> str:
    """Choose one architecture for the task, shared across modes and prefixes."""
    if config.dl_core_task_name is None:
        return "1dcnn"
    return preferences.get(config.dl_core_task_name, "1dcnn")


def empty_string_series(frame: pd.DataFrame) -> pd.Series:
    """Return an empty normalized string series aligned to the frame index."""
    return pd.Series(pd.NA, index=frame.index, dtype="string")


def build_video_vs_baseline_task(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the explicit binary video-vs-baseline task with robust workload matching."""
    workload = normalize_for_match(manifest_df["workload"]) if "workload" in manifest_df.columns else empty_string_series(manifest_df)
    branch = normalize_for_match(manifest_df["dataset_branch"]) if "dataset_branch" in manifest_df.columns else empty_string_series(manifest_df)
    task_type = normalize_for_match(manifest_df["task_type"]) if "task_type" in manifest_df.columns else empty_string_series(manifest_df)

    workload_text = workload.fillna("")

    baseline_exact = {"idle", "firefox_open", "browser_open", "vpn_on"}
    baseline_contains = ["firefox", "browser_open", "browser-open", "browser_only", "browser-only", "browser only", "vpn"]
    video_exact = {"youtube_video", "vlc_playback", "twitch_stream", "tiktok_stream"}

    baseline_mask = workload.isin(baseline_exact)
    for token in baseline_contains:
        baseline_mask = baseline_mask | workload_text.str.contains(token, regex=False)

    video_mask = (
        branch.eq("ffmpeg")
        | task_type.isin({"decode", "encoding", "encode", "transcode", "decoding", "streaming", "playback"})
        | workload.isin(video_exact)
        | workload_text.str.startswith(("decode_", "encode_", "transcode_"))
    )

    ambiguous = baseline_mask & video_mask
    recognized = (baseline_mask | video_mask) & ~ambiguous

    filtered = manifest_df.loc[recognized].copy()
    filtered["binary_video_vs_baseline"] = np.where(
        video_mask.loc[recognized].to_numpy(),
        "video_related",
        "baseline_non_video",
    )

    observed_baseline = sorted(
        filtered.loc[filtered["binary_video_vs_baseline"].eq("baseline_non_video"), "workload"]
        .astype("string")
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    observed_video = sorted(
        filtered.loc[filtered["binary_video_vs_baseline"].eq("video_related"), "workload"]
        .astype("string")
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    omitted_workloads = sorted(
        set(workload.dropna().astype(str).tolist())
        - set(filtered["workload"].astype("string").dropna().astype(str).tolist())
    )

    mapping_payload = {
        "semantic_mapping": {"0": "baseline_non_video", "1": "video_related"},
        "baseline_definition": {
            "exact_workload_aliases": sorted(baseline_exact),
            "contains_tokens": baseline_contains,
            "observed_workloads_in_subset": observed_baseline,
        },
        "video_definition": {
            "exact_manual_workload_aliases": sorted(video_exact),
            "includes_all_ffmpeg_rows": True,
            "includes_streaming_playback_task_types": ["playback", "streaming"],
            "observed_workloads_in_subset": observed_video,
        },
        "omitted_workloads_after_mapping": omitted_workloads,
        "ambiguous_rows_dropped": int(ambiguous.sum()),
    }

    notes = [
        "Mapped baseline / non-video rows using robust aliases for idle, firefox/browser-open variants, and vpn_on.",
        "Mapped video rows using all FFmpeg rows plus YouTube/VLC/Twitch/TikTok manual video workloads.",
    ]
    if mapping_payload["ambiguous_rows_dropped"]:
        notes.append(f"Dropped {mapping_payload['ambiguous_rows_dropped']} ambiguous rows that matched both baseline and video rules.")
    if omitted_workloads:
        notes.append("Workloads omitted from the binary task: " + ", ".join(omitted_workloads))

    return filtered, {"filter_notes": notes, "binary_mapping": mapping_payload}


def filter_workload_all(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 2: all rows with non-missing workload."""
    workload = normalize_text_series(manifest_df["workload"])
    mask = workload.notna()
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Used all rows with non-missing workload."]}


def filter_ffmpeg_task_type(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 3: FFmpeg task-type classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_text_series(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.notna()
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered dataset_branch == 'ffmpeg' and non-missing task_type."]}


def filter_ffmpeg_decode_codec(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 4: FFmpeg decode/decoding input codec classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_for_match(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"decode", "decoding"})
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'decode', 'decoding'}."]}


def filter_ffmpeg_resolution(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 5: FFmpeg resolution classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    mask = branch.eq("ffmpeg")
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered dataset_branch == 'ffmpeg'."]}


def filter_vlc_resolution(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 6: VLC-only resolution classification with robust matching."""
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


def filter_ffmpeg_encode_codec(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 7: FFmpeg encode/encoding output codec classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_for_match(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"encode", "encoding"})
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'encode', 'encoding'}."]}


def filter_ffmpeg_transcode_codec(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 8: FFmpeg transcode/transcoding target codec classification."""
    branch = normalize_for_match(manifest_df["dataset_branch"])
    task_type = normalize_for_match(manifest_df["task_type"])
    mask = branch.eq("ffmpeg") & task_type.isin({"transcode", "transcoding"})
    filtered = manifest_df.loc[mask].copy()
    return filtered, {"filter_notes": ["Filtered FFmpeg rows with task_type in {'transcode', 'transcoding'}."]}


def filter_youtube_resolution(manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Task 9: YouTube-only resolution classification with robust matching."""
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


def prepare_task_dataframe(
    manifest_df: pd.DataFrame,
    config: TaskConfig,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply task filtering and normalize the task target column."""
    if FILE_ID_COLUMN not in manifest_df.columns:
        raise KeyError(f"Required column '{FILE_ID_COLUMN}' is missing from the manifest.")

    filtered_df, filter_summary = config.filter_fn(manifest_df)
    filtered_df = filtered_df.copy()
    if config.target_column not in filtered_df.columns:
        raise KeyError(f"Target column '{config.target_column}' is missing after task filtering.")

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


def load_reusable_splits(
    config: TaskConfig,
    file_df: pd.DataFrame,
    suite_root: Path,
    source_label: str,
    logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]] | None:
    """Load and validate reusable file-level splits from DL_Core or baseline_suite."""
    split_dir = suite_root / config.task_folder / "splits"
    expected_files = [split_dir / f"{name}_files.csv" for name in CORE.SPLIT_FILE_NAMES.values()]
    if not all(path.exists() for path in expected_files):
        return None

    current_lookup = file_df.set_index(FILE_ID_COLUMN, drop=False)
    current_ids = set(current_lookup.index.astype(str))
    export_splits: dict[str, pd.DataFrame] = {}
    current_splits: dict[str, pd.DataFrame] = {}
    split_sets: dict[str, set[str]] = {}

    for split_name, short_name in CORE.SPLIT_FILE_NAMES.items():
        file_path = split_dir / f"{short_name}_files.csv"
        split_frame = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)
        require_columns(split_frame, [FILE_ID_COLUMN], str(file_path))
        split_frame[FILE_ID_COLUMN] = normalize_text_series(split_frame[FILE_ID_COLUMN])
        split_frame = split_frame.loc[split_frame[FILE_ID_COLUMN].notna()].copy()
        file_ids = split_frame[FILE_ID_COLUMN].astype(str).tolist()

        if len(file_ids) != len(set(file_ids)):
            logger.warning("%s split '%s' has duplicate file IDs; not reusing it.", source_label, file_path)
            return None
        if set(file_ids) - current_ids:
            logger.warning("%s split '%s' includes file IDs absent from the current task subset.", source_label, file_path)
            return None
        if "target_label" in split_frame.columns:
            external_targets = split_frame.set_index(FILE_ID_COLUMN)["target_label"].astype(str)
            current_targets = current_lookup.loc[file_ids, "target_label"].astype(str)
            if (external_targets.loc[file_ids].to_numpy() != current_targets.to_numpy()).any():
                logger.warning("%s split '%s' does not match current target labels for this task.", source_label, file_path)
                return None

        export_splits[split_name] = split_frame.copy()
        current_splits[split_name] = current_lookup.loc[file_ids].reset_index(drop=True)
        split_sets[split_name] = set(file_ids)

    if split_sets["train"] & split_sets["val"] or split_sets["train"] & split_sets["test"] or split_sets["val"] & split_sets["test"]:
        logger.warning("%s splits for %s overlap and cannot be reused.", source_label, config.task_folder)
        return None

    validate_file_splits(current_splits)
    summary = {
        "split_method": f"reused_{source_label.lower()}_file_splits",
        "split_source": source_label,
        "file_counts": {name: int(len(frame)) for name, frame in current_splits.items()},
        "window_counts": None,
        "split_notes": [],
        "rare_classes_train_only": {},
    }
    logger.info("Reusing %s file-level splits for %s.", source_label, config.task_folder)
    return current_splits, export_splits, summary


def get_or_create_splits(
    task_df: pd.DataFrame,
    file_df: pd.DataFrame,
    config: TaskConfig,
    dl_core_root: Path,
    baseline_root: Path,
    logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]]:
    """Reuse file-level splits from DL_Core or baseline_suite, else create new safe splits."""
    reused = load_reusable_splits(config, file_df, dl_core_root, "DL_Core", logger)
    if reused is None:
        reused = load_reusable_splits(config, file_df, baseline_root, "baseline_suite", logger)

    if reused is None:
        file_splits, split_summary = split_file_level_data(file_df, logger)
        split_summary["split_source"] = "newly_created"
        window_splits = build_window_splits(task_df, file_splits)
        export_file_splits, export_window_splits = finalize_split_frames(file_splits, window_splits)
    else:
        file_splits, export_file_splits, split_summary = reused
        window_splits = build_window_splits(task_df, file_splits)
        _, export_window_splits = finalize_split_frames(file_splits, window_splits)

    split_summary["window_counts"] = {name: int(len(frame)) for name, frame in window_splits.items()}
    return file_splits, window_splits, export_file_splits, export_window_splits, split_summary


def save_split_bundle(
    prefix_dirs: dict[str, Path],
    export_file_splits: dict[str, pd.DataFrame],
    export_window_splits: dict[str, pd.DataFrame],
    split_summary: dict[str, Any],
    prefix_plan: PrefixPlan,
) -> None:
    """Save split CSVs and split summary JSON for one prefix folder."""
    split_dir = prefix_dirs["splits"]
    payload = dict(split_summary)
    payload.update(
        {
            "prefix_requested_seconds": prefix_plan.requested_seconds,
            "prefix_requested_samples": prefix_plan.requested_samples,
            "prefix_effective_seconds": prefix_plan.effective_seconds,
            "prefix_effective_samples": prefix_plan.prefix_samples,
            "prefix_was_clipped_to_available_window": prefix_plan.was_clipped,
        }
    )
    for split_name, short_name in CORE.SPLIT_FILE_NAMES.items():
        export_file_splits[split_name].to_csv(split_dir / f"{short_name}_files.csv", index=False, encoding="utf-8-sig")
        export_window_splits[split_name].to_csv(split_dir / f"{short_name}_windows.csv", index=False, encoding="utf-8-sig")
    save_json(split_dir / "split_summary.json", payload)


def leakage_summary(
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    split_summary: dict[str, Any],
) -> dict[str, Any]:
    """Create the required file-leakage summary artifact."""
    file_sets = {name: set(frame[FILE_ID_COLUMN].astype(str)) for name, frame in file_splits.items()}
    return {
        "split_source": split_summary.get("split_source"),
        "split_method": split_summary.get("split_method"),
        "file_counts": split_summary.get("file_counts"),
        "window_counts": split_summary.get("window_counts"),
        "file_overlap_counts": {
            "train_val": len(file_sets["train"] & file_sets["val"]),
            "train_test": len(file_sets["train"] & file_sets["test"]),
            "val_test": len(file_sets["val"] & file_sets["test"]),
        },
        "windows_cover_full_task_subset": sum(len(frame) for frame in window_splits.values()) == sum(split_summary.get("window_counts", {}).values()),
    }


def save_normalization_params(
    means: np.ndarray,
    stds: np.ndarray,
    channels: list[str],
    feature_mode: str,
    metrics_dir: Path,
    train_shape: tuple[int, ...],
) -> None:
    """Save train-set-only normalization parameters for the chosen feature mode."""
    path = metrics_dir / "normalization_params.json"
    payload = {
        "feature_mode": feature_mode,
        "channels": channels,
        "mean_by_channel": {channel: float(value) for channel, value in zip(channels, means)},
        "std_by_channel": {channel: float(value) for channel, value in zip(channels, stds)},
        "computed_from_train_shape": list(train_shape),
    }
    save_json(path, payload)


def save_class_mapping(
    label_encoder: LabelEncoder,
    metrics_dir: Path,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    """Save class-label mappings, optionally with task-specific metadata."""
    path = metrics_dir / "class_mapping.json"
    classes = [str(label) for label in label_encoder.classes_.tolist()]
    payload = {
        "classes_in_order": classes,
        "label_to_index": {label: int(index) for index, label in enumerate(classes)},
        "index_to_label": {str(index): label for index, label in enumerate(classes)},
    }
    if extra_payload:
        payload.update(extra_payload)
    save_json(path, payload)


def save_metrics_bundle(
    prefix_dirs: dict[str, Path],
    feature_mode: str,
    chosen_model_name: str,
    backend: Any,
    n_classes: int,
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    val_eval: dict[str, Any],
    test_eval: dict[str, Any],
) -> None:
    """Save per-prefix metrics, confusion matrices, and reports."""
    metrics_dir = prefix_dirs["metrics"]
    figures_dir = prefix_dirs["figures"]
    reports_dir = prefix_dirs["reports"]

    random_chance = 1.0 / float(n_classes)
    twice_random = 2.0 * random_chance

    overall_rows = []
    for split_key, split_name, bundle in [("val", "validation", val_eval), ("test", "test", test_eval)]:
        overall_rows.append(
            {
                "feature_mode": feature_mode,
                "chosen_model_name": chosen_model_name,
                "backend": backend.name,
                "backend_version": backend.version,
                "split": split_name,
                "n_windows": int(len(window_splits[split_key])),
                "n_files": int(len(file_splits[split_key])),
                **bundle["overall"],
                "random_chance_baseline": random_chance,
                "twice_random_threshold": twice_random,
                "accuracy_exceeds_twice_random": bool(bundle["overall"]["accuracy"] > twice_random),
                "macro_f1_exceeds_random_chance": bool(bundle["overall"]["macro_f1"] > random_chance),
            }
        )
    pd.DataFrame(overall_rows).to_csv(metrics_dir / "overall_metrics.csv", index=False, encoding="utf-8-sig")

    val_eval["per_class"].to_csv(metrics_dir / "per_class_metrics_validation.csv", index=False, encoding="utf-8-sig")
    test_eval["per_class"].to_csv(metrics_dir / "per_class_metrics_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(val_eval["cm"], index=val_eval["labels"], columns=val_eval["labels"]).to_csv(metrics_dir / "confusion_matrix_validation.csv", encoding="utf-8-sig")
    pd.DataFrame(test_eval["cm"], index=test_eval["labels"], columns=test_eval["labels"]).to_csv(metrics_dir / "confusion_matrix_test.csv", encoding="utf-8-sig")
    save_confusion_matrix_figure(val_eval["cm"], val_eval["labels"], f"{pretty_model_name(chosen_model_name)} Validation Confusion Matrix", figures_dir / "confusion_matrix_validation.png")
    save_confusion_matrix_figure(test_eval["cm"], test_eval["labels"], f"{pretty_model_name(chosen_model_name)} Test Confusion Matrix", figures_dir / "confusion_matrix_test.png")
    write_text(reports_dir / "classification_report_validation.txt", val_eval["report_text"])
    write_text(reports_dir / "classification_report_test.txt", test_eval["report_text"])


def build_prefix_summary(summary: dict[str, Any]) -> str:
    """Render a readable markdown summary for one prefix."""
    lines = [
        f"# {summary['task_name']} | {summary['feature_mode']} | {summary['prefix_folder']}",
        "",
        f"- Task group: `{summary['task_group']}`",
        f"- Target: `{summary['target_column']}`",
        f"- Feature mode: `{summary['feature_mode']}`",
        f"- Feature channels: {', '.join(summary['feature_channels'])}",
        f"- Status: `{summary['status']}`",
        f"- Chosen model: `{summary['chosen_model_name']}`",
        f"- Backend: `{summary['backend_name']}` ({summary['backend_version']})",
        f"- Requested prefix: {summary['prefix_requested_seconds']:.1f} s ({summary['prefix_requested_samples']} samples)",
        f"- Effective prefix: {summary['prefix_effective_seconds']:.4f} s ({summary['prefix_effective_samples']} samples)",
        f"- Sampling rate: {summary['sampling_rate_hz']:.6f} Hz",
        f"- Windows used: {summary['number_of_windows_used']}",
        f"- Files used: {summary['number_of_files_used']}",
        f"- Number of classes: {summary['number_of_classes']}",
        f"- Split source: `{summary['split_source']}`",
    ]
    if summary.get("validation_accuracy") is not None:
        lines += ["", "## Validation", f"- Accuracy: {summary['validation_accuracy']:.4f}", f"- Macro F1: {summary['validation_macro_f1']:.4f}"]
    if summary.get("test_accuracy") is not None:
        lines += [
            "",
            "## Test",
            f"- Accuracy: {summary['test_accuracy']:.4f}",
            f"- Macro Precision: {summary['test_macro_precision']:.4f}",
            f"- Macro Recall: {summary['test_macro_recall']:.4f}",
            f"- Macro F1: {summary['test_macro_f1']:.4f}",
            f"- Weighted F1: {summary['weighted_f1']:.4f}",
            f"- Random-chance baseline: {summary['random_chance_baseline']:.4f}",
            f"- Twice-random threshold: {summary['twice_random_threshold']:.4f}",
            f"- Accuracy exceeds twice-random threshold: `{summary['accuracy_exceeds_twice_random']}`",
            f"- Macro F1 exceeds random-chance baseline: `{summary['macro_f1_exceeds_random_chance']}`",
        ]
        if summary.get("macro_f1_vs_full_window_ratio") is not None:
            lines.append(f"- Macro F1 vs full-window ratio: {summary['macro_f1_vs_full_window_ratio']:.4f}")
    if summary.get("binary_mapping"):
        lines += [
            "",
            "## Binary Mapping",
            f"- Class 0: {summary['binary_mapping']['semantic_mapping']['0']}",
            f"- Class 1: {summary['binary_mapping']['semantic_mapping']['1']}",
            f"- Baseline workloads observed: {', '.join(summary['binary_mapping']['baseline_definition']['observed_workloads_in_subset']) or 'none'}",
            f"- Video workloads observed: {', '.join(summary['binary_mapping']['video_definition']['observed_workloads_in_subset']) or 'none'}",
        ]
    if summary.get("warnings"):
        lines += ["", "## Warnings"] + [f"- {warning}" for warning in summary["warnings"]]
    if summary.get("skip_reason"):
        lines += ["", "## Skip Reason", summary["skip_reason"]]
    return "\n".join(lines)


def write_prefix_summary(summary: dict[str, Any], prefix_dirs: dict[str, Path]) -> None:
    """Write per-prefix JSON and markdown reports."""
    save_json(prefix_dirs["reports"] / "prefix_summary.json", summary)
    write_text(prefix_dirs["reports"] / "prefix_summary.md", build_prefix_summary(summary))


def plot_prefix_curve(rows: list[dict[str, Any]], metric_key: str, title: str, ylabel: str, output_path: Path) -> None:
    """Plot one metric against prefix length for a single task and feature mode."""
    usable = [row for row in rows if row.get(metric_key) is not None and row.get("status") != "skipped"]
    fig, ax = plt.subplots(figsize=(8, 5))
    if usable:
        usable = sorted(usable, key=lambda row: float(row["prefix_requested_seconds"]))
        x_values = [float(row["prefix_requested_seconds"]) for row in usable]
        y_values = [float(row[metric_key]) for row in usable]
        ax.plot(x_values, y_values, marker="o", linewidth=2.5, color="#0A6C74")
        ax.set_xticks(x_values)
    else:
        ax.text(0.5, 0.5, "No completed prefixes", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_xlabel("Prefix Length (seconds)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def earliest_prefix(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> float | None:
    """Return the earliest requested prefix that satisfies a predicate."""
    candidates = [row for row in rows if row.get("status") != "skipped" and predicate(row)]
    if not candidates:
        return None
    return float(sorted(candidates, key=lambda row: float(row["prefix_requested_seconds"]))[0]["prefix_requested_seconds"])


def get_mode_channel_indices(mode: FeatureMode) -> list[int]:
    """Resolve channel indices for a feature mode against the canonical full7 order."""
    missing = [channel for channel in mode.channels if channel not in FULL7_CHANNELS]
    if missing:
        raise ValueError(f"Feature mode '{mode.name}' contains channels absent from the canonical full7 list: {missing}")
    return [FULL7_CHANNELS.index(channel) for channel in mode.channels]


def run_prefix(
    prefix_dirs: dict[str, Path],
    config: TaskConfig,
    mode: FeatureMode,
    task_df: pd.DataFrame,
    file_df: pd.DataFrame,
    x_sequences_mode: np.ndarray,
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    export_file_splits: dict[str, pd.DataFrame],
    export_window_splits: dict[str, pd.DataFrame],
    split_summary: dict[str, Any],
    chosen_model_name: str,
    prefix_plan: PrefixPlan,
    backend: Any,
    sampling_info: dict[str, Any],
    binary_mapping: dict[str, Any] | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Train and evaluate the chosen architecture for one task/mode/prefix."""
    save_pre_split_distributions(task_df, file_df, prefix_dirs)
    save_split_bundle(prefix_dirs, export_file_splits, export_window_splits, split_summary, prefix_plan)
    save_json(prefix_dirs["metrics"] / "leakage_indicator_summary.json", leakage_summary(file_splits, window_splits, split_summary))

    summary = {
        "task_name": config.task_name,
        "task_folder": config.task_folder,
        "task_group": config.task_group,
        "target_column": config.target_column,
        "feature_mode": mode.name,
        "feature_channels": mode.channels,
        "prefix_folder": prefix_plan.folder_name,
        "prefix_requested_seconds": prefix_plan.requested_seconds,
        "prefix_requested_samples": prefix_plan.requested_samples,
        "prefix_effective_seconds": prefix_plan.effective_seconds,
        "prefix_effective_samples": prefix_plan.prefix_samples,
        "sampling_rate_hz": float(sampling_info["sample_rate_hz"]),
        "chosen_model_name": chosen_model_name,
        "backend_name": backend.name,
        "backend_version": backend.version,
        "number_of_windows_used": int(len(task_df)),
        "number_of_files_used": int(len(file_df)),
        "number_of_classes": int(file_df["target_label"].nunique()),
        "split_source": split_summary.get("split_source"),
        "status": "skipped",
        "skip_reason": None,
        "warnings": [],
        "binary_mapping": binary_mapping,
        "validation_accuracy": None,
        "validation_macro_precision": None,
        "validation_macro_recall": None,
        "validation_macro_f1": None,
        "test_accuracy": None,
        "test_macro_precision": None,
        "test_macro_recall": None,
        "test_macro_f1": None,
        "weighted_f1": None,
        "random_chance_baseline": None,
        "twice_random_threshold": None,
        "accuracy_exceeds_twice_random": None,
        "macro_f1_exceeds_random_chance": None,
        "macro_f1_vs_full_window_ratio": None,
    }
    if prefix_plan.was_clipped:
        summary["warnings"].append(
            f"Requested {prefix_plan.requested_seconds:.1f}s exceeded the available window; used {prefix_plan.effective_seconds:.4f}s instead."
        )

    try:
        train_idx = window_splits["train"][WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)
        val_idx = window_splits["val"][WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)
        test_idx = window_splits["test"][WINDOW_INDEX_COLUMN].to_numpy(dtype=np.int64)

        x_train = x_sequences_mode[train_idx, : prefix_plan.prefix_samples, :].astype(np.float32, copy=False)
        x_val = x_sequences_mode[val_idx, : prefix_plan.prefix_samples, :].astype(np.float32, copy=False)
        x_test = x_sequences_mode[test_idx, : prefix_plan.prefix_samples, :].astype(np.float32, copy=False)

        y_train_labels = window_splits["train"]["target_label"].astype(str).to_numpy()
        y_val_labels = window_splits["val"]["target_label"].astype(str).to_numpy()
        y_test_labels = window_splits["test"]["target_label"].astype(str).to_numpy()

        label_encoder = LabelEncoder()
        label_encoder.fit(y_train_labels)
        y_train = label_encoder.transform(y_train_labels)
        y_val = label_encoder.transform(y_val_labels)
        y_test = label_encoder.transform(y_test_labels)

        means, stds = compute_normalization_params(x_train)
        x_train = apply_channel_normalization(x_train, means, stds)
        x_val = apply_channel_normalization(x_val, means, stds)
        x_test = apply_channel_normalization(x_test, means, stds)

        save_normalization_params(means, stds, mode.channels, mode.name, prefix_dirs["metrics"], tuple(x_train.shape))
        class_mapping_extra = {"feature_mode": mode.name}
        if binary_mapping is not None:
            class_mapping_extra["semantic_binary_mapping"] = binary_mapping
        save_class_mapping(label_encoder, prefix_dirs["metrics"], class_mapping_extra)

        class_weight_dict, class_weight_vector = build_class_weights(y_train)
        input_shape = (int(x_train.shape[1]), int(x_train.shape[2]))
        model_ext = ".keras" if backend.name == "tensorflow" else ".pt"
        model_path = prefix_dirs["models"] / f"model{model_ext}"
        best_path = prefix_dirs["models"] / f"best_weights{model_ext}"
        history_path = prefix_dirs["reports"] / "training_history.json"
        curve_path = prefix_dirs["figures"] / "training_curve.png"

        if backend.name == "tensorflow":
            builder = build_tf_1dcnn if chosen_model_name == "1dcnn" else build_tf_cnnlstm
            trained_model, _history, _artifacts = train_tensorflow_model(
                chosen_model_name,
                builder(input_shape, len(label_encoder.classes_)),
                x_train,
                y_train,
                x_val,
                y_val,
                class_weight_dict,
                model_path,
                best_path,
                history_path,
                curve_path,
            )
            _val_probabilities, val_pred = predict_tensorflow_model(trained_model, x_val)
            _test_probabilities, test_pred = predict_tensorflow_model(trained_model, x_test)
        else:
            trained_model, _history, _artifacts = train_torch_model(
                chosen_model_name,
                create_torch_model(chosen_model_name, input_shape, len(label_encoder.classes_)),
                x_train,
                y_train,
                x_val,
                y_val,
                class_weight_vector,
                model_path,
                best_path,
                history_path,
                curve_path,
            )
            _val_probabilities, val_pred = predict_torch_model(trained_model, x_val)
            _test_probabilities, test_pred = predict_torch_model(trained_model, x_test)

        val_labels = label_encoder.inverse_transform(val_pred)
        test_labels = label_encoder.inverse_transform(test_pred)
        val_overall, val_per_class, val_cm, val_order, _val_report_dict, val_text = evaluate_predictions(y_val_labels, val_labels)
        test_overall, test_per_class, test_cm, test_order, _test_report_dict, test_text = evaluate_predictions(y_test_labels, test_labels)

        val_eval = {"overall": val_overall, "per_class": val_per_class, "cm": val_cm, "labels": val_order, "report_text": val_text}
        test_eval = {"overall": test_overall, "per_class": test_per_class, "cm": test_cm, "labels": test_order, "report_text": test_text}
        save_metrics_bundle(prefix_dirs, mode.name, chosen_model_name, backend, len(label_encoder.classes_), file_splits, window_splits, val_eval, test_eval)

        random_chance = 1.0 / float(len(label_encoder.classes_))
        twice_random = 2.0 * random_chance
        summary.update(
            {
                "validation_accuracy": float(val_overall["accuracy"]),
                "validation_macro_precision": float(val_overall["macro_precision"]),
                "validation_macro_recall": float(val_overall["macro_recall"]),
                "validation_macro_f1": float(val_overall["macro_f1"]),
                "test_accuracy": float(test_overall["accuracy"]),
                "test_macro_precision": float(test_overall["macro_precision"]),
                "test_macro_recall": float(test_overall["macro_recall"]),
                "test_macro_f1": float(test_overall["macro_f1"]),
                "weighted_f1": float(test_overall["weighted_f1"]),
                "random_chance_baseline": random_chance,
                "twice_random_threshold": twice_random,
                "accuracy_exceeds_twice_random": bool(test_overall["accuracy"] > twice_random),
                "macro_f1_exceeds_random_chance": bool(test_overall["macro_f1"] > random_chance),
                "status": "warning" if summary["warnings"] else "completed",
            }
        )
        logger.info(
            "Completed %s | %s | %s using %s: val macro F1=%.4f, test macro F1=%.4f, test accuracy=%.4f",
            config.task_folder,
            mode.name,
            prefix_plan.folder_name,
            chosen_model_name,
            summary["validation_macro_f1"],
            summary["test_macro_f1"],
            summary["test_accuracy"],
        )
    except Exception as exc:
        summary["skip_reason"] = f"prefix training/evaluation failed: {exc}"
        logger.exception("Failed %s | %s | %s: %s", config.task_folder, mode.name, prefix_plan.folder_name, exc)

    write_prefix_summary(summary, prefix_dirs)
    return summary


def task_summary_markdown(task: dict[str, Any]) -> str:
    """Create a concise task-level markdown summary."""
    lines = [
        f"# {task['task_name']}",
        "",
        f"- Feature mode: `{task['feature_mode']}`",
        f"- Task folder: `{task['task_folder']}`",
        f"- Task group: `{task['task_group']}`",
        f"- Target: `{task['target_column']}`",
        f"- Status: `{task['status']}`",
        f"- Chosen model: `{task['chosen_model_name']}`",
        f"- Split source: `{task.get('split_source')}`",
        f"- Windows used: {task['number_of_windows_used']}",
        f"- Files used: {task['number_of_files_used']}",
        f"- Number of classes: {task['number_of_classes']}",
        f"- Best prefix by test macro F1: {task.get('best_prefix_by_test_macro_f1')}",
        f"- Full-window 5s test macro F1: {task.get('full_window_5s_test_macro_f1')}",
        f"- Earliest prefix reaching 90% of full: {task.get('earliest_prefix_90pct_of_full')}",
        f"- Earliest prefix above twice-random accuracy: {task.get('earliest_prefix_above_twice_random_accuracy')}",
        f"- Earliest prefix with macro F1 >= 0.80: {task.get('earliest_prefix_macro_f1_ge_0_80')}",
        "",
        "## Prefix Comparison",
        "",
        "| Prefix (s) | Samples | Validation Macro F1 | Test Macro F1 | Test Accuracy | Ratio vs Full | Status |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in task["prefix_results"]:
        ratio = "-" if row.get("macro_f1_vs_full_window_ratio") is None else f"{row['macro_f1_vs_full_window_ratio']:.4f}"
        val_macro = "-" if row.get("validation_macro_f1") is None else f"{row['validation_macro_f1']:.4f}"
        test_macro = "-" if row.get("test_macro_f1") is None else f"{row['test_macro_f1']:.4f}"
        test_acc = "-" if row.get("test_accuracy") is None else f"{row['test_accuracy']:.4f}"
        lines.append(f"| {row['prefix_requested_seconds']:.1f} | {row['prefix_effective_samples']} | {val_macro} | {test_macro} | {test_acc} | {ratio} | {row['status']} |")
    if task.get("binary_mapping"):
        lines += [
            "",
            "## Binary Mapping",
            f"- Class 0: {task['binary_mapping']['semantic_mapping']['0']}",
            f"- Class 1: {task['binary_mapping']['semantic_mapping']['1']}",
            f"- Baseline workloads observed: {', '.join(task['binary_mapping']['baseline_definition']['observed_workloads_in_subset']) or 'none'}",
            f"- Video workloads observed: {', '.join(task['binary_mapping']['video_definition']['observed_workloads_in_subset']) or 'none'}",
        ]
    if task.get("warnings"):
        lines += ["", "## Warnings"] + [f"- {warning}" for warning in task["warnings"]]
    return "\n".join(lines)


def build_prefix_comparison_rows(config: TaskConfig, mode: FeatureMode, chosen_model_name: str, prefix_results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the required one-row-per-prefix comparison table."""
    return pd.DataFrame(
        [
            {
                "task_name": config.task_name,
                "task_group": config.task_group,
                "feature_mode": mode.name,
                "prefix_seconds": float(row["prefix_requested_seconds"]),
                "prefix_samples": int(row["prefix_effective_samples"]),
                "number_of_windows_used": int(row["number_of_windows_used"]),
                "number_of_files_used": int(row["number_of_files_used"]),
                "number_of_classes": int(row["number_of_classes"]),
                "chosen_model_name": chosen_model_name,
                "validation_accuracy": row.get("validation_accuracy"),
                "validation_macro_f1": row.get("validation_macro_f1"),
                "test_accuracy": row.get("test_accuracy"),
                "test_macro_f1": row.get("test_macro_f1"),
                "weighted_f1": row.get("weighted_f1"),
                "random_chance_baseline": row.get("random_chance_baseline"),
                "twice_random_threshold": row.get("twice_random_threshold"),
                "accuracy_exceeds_twice_random": row.get("accuracy_exceeds_twice_random"),
                "macro_f1_vs_full_window_ratio": row.get("macro_f1_vs_full_window_ratio"),
                "status": row.get("status"),
            }
            for row in prefix_results
        ]
    ).sort_values("prefix_seconds", kind="mergesort").reset_index(drop=True)


def save_binary_mapping_if_needed(task_root: Path, binary_mapping: dict[str, Any] | None) -> None:
    """Save the explicit binary video-vs-baseline mapping once per task root if applicable."""
    if binary_mapping is not None:
        save_json(task_root / BASELINE_VIDEO_MAPPING_FILENAME, binary_mapping)


def run_mode_task(
    config: TaskConfig,
    mode: FeatureMode,
    task_dirs: dict[str, Any],
    x_sequences: np.ndarray,
    task_df: pd.DataFrame,
    file_df: pd.DataFrame,
    file_splits: dict[str, pd.DataFrame],
    window_splits: dict[str, pd.DataFrame],
    export_file_splits: dict[str, pd.DataFrame],
    export_window_splits: dict[str, pd.DataFrame],
    split_summary: dict[str, Any],
    chosen_model_name: str,
    prefix_plans: list[PrefixPlan],
    sampling_info: dict[str, Any],
    backend: Any,
    binary_mapping: dict[str, Any] | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run one task end-to-end for one feature mode."""
    logger.info("")
    logger.info("=== %s | %s | %s ===", config.task_folder, mode.name, config.task_name)
    logger.info("Mode %s uses channels: %s", mode.name, ", ".join(mode.channels))
    logger.info(
        "Split source for %s: %s | method: %s | file counts: %s | window counts: %s",
        config.task_folder,
        split_summary.get("split_source"),
        split_summary.get("split_method"),
        split_summary.get("file_counts"),
        split_summary.get("window_counts"),
    )

    save_binary_mapping_if_needed(task_dirs["root"], binary_mapping)
    warnings: list[str] = []
    if config.limited_data_note:
        warnings.append(config.limited_data_note)
    warnings.extend(split_summary.get("split_notes", []))
    if split_summary.get("rare_classes_train_only"):
        warnings.append("Rare classes kept in train only: " + ", ".join(f"{label}={count}" for label, count in split_summary["rare_classes_train_only"].items()))

    summary = {
        "task_name": config.task_name,
        "task_folder": config.task_folder,
        "task_group": config.task_group,
        "target_column": config.target_column,
        "feature_mode": mode.name,
        "feature_channels": mode.channels,
        "chosen_model_name": chosen_model_name,
        "number_of_windows_used": int(len(task_df)),
        "number_of_files_used": int(len(file_df)),
        "number_of_classes": int(file_df["target_label"].nunique()),
        "split_source": split_summary.get("split_source"),
        "status": "skipped",
        "warnings": warnings,
        "binary_mapping": binary_mapping,
        "prefix_results": [],
    }

    mode_indices = get_mode_channel_indices(mode)
    x_mode = x_sequences[:, :, mode_indices]

    for plan in prefix_plans:
        result = run_prefix(
            prefix_dirs=task_dirs["prefixes"][plan.folder_name],
            config=config,
            mode=mode,
            task_df=task_df,
            file_df=file_df,
            x_sequences_mode=x_mode,
            file_splits=file_splits,
            window_splits=window_splits,
            export_file_splits=export_file_splits,
            export_window_splits=export_window_splits,
            split_summary=split_summary,
            chosen_model_name=chosen_model_name,
            prefix_plan=plan,
            backend=backend,
            sampling_info=sampling_info,
            binary_mapping=binary_mapping,
            logger=logger,
        )
        summary["prefix_results"].append(result)

    full_row = next((row for row in summary["prefix_results"] if np.isclose(float(row["prefix_requested_seconds"]), 5.0)), None)
    full_macro = None if full_row is None or full_row.get("test_macro_f1") is None else float(full_row["test_macro_f1"])
    for plan, row in zip(prefix_plans, summary["prefix_results"]):
        if full_macro and row.get("test_macro_f1") is not None:
            row["macro_f1_vs_full_window_ratio"] = float(row["test_macro_f1"]) / full_macro
        write_prefix_summary(row, task_dirs["prefixes"][plan.folder_name])

    completed = [row for row in summary["prefix_results"] if row.get("status") != "skipped" and row.get("test_macro_f1") is not None]
    best_row = None if not completed else sorted(completed, key=lambda row: (float(row["test_macro_f1"]), -float(row["prefix_requested_seconds"])), reverse=True)[0]

    summary.update(
        {
            "best_prefix_by_test_macro_f1": None if best_row is None else float(best_row["prefix_requested_seconds"]),
            "best_prefix_test_macro_f1": None if best_row is None else float(best_row["test_macro_f1"]),
            "full_window_5s_test_macro_f1": full_macro,
            "earliest_prefix_90pct_of_full": earliest_prefix(summary["prefix_results"], lambda row: row.get("macro_f1_vs_full_window_ratio") is not None and float(row["macro_f1_vs_full_window_ratio"]) >= 0.90),
            "earliest_prefix_above_twice_random_accuracy": earliest_prefix(summary["prefix_results"], lambda row: bool(row.get("accuracy_exceeds_twice_random"))),
            "earliest_prefix_macro_f1_ge_0_80": earliest_prefix(summary["prefix_results"], lambda row: row.get("test_macro_f1") is not None and float(row["test_macro_f1"]) >= 0.80),
            "status": "warning" if warnings or config.task_group == "exploratory" or any(row.get("status") == "warning" for row in summary["prefix_results"]) else ("completed" if completed else "skipped"),
        }
    )

    comparison_rows = build_prefix_comparison_rows(config, mode, chosen_model_name, summary["prefix_results"])
    comparison_rows.to_csv(task_dirs["root"] / "prefix_comparison.csv", index=False, encoding="utf-8-sig")
    save_json(task_dirs["root"] / "prefix_comparison.json", comparison_rows.to_dict(orient="records"))
    plot_prefix_curve(summary["prefix_results"], "test_macro_f1", f"Test Macro F1 vs Prefix Length ({mode.name})", "Test Macro F1", task_dirs["root"] / "prefix_macro_f1_curve.png")
    plot_prefix_curve(summary["prefix_results"], "test_accuracy", f"Test Accuracy vs Prefix Length ({mode.name})", "Test Accuracy", task_dirs["root"] / "prefix_accuracy_curve.png")
    write_text(task_dirs["root"] / "task_live_inference_summary.md", task_summary_markdown(summary))
    logger.info("Finished %s | %s with status %s. Best prefix=%s, best test macro F1=%s", config.task_folder, mode.name, summary["status"], summary.get("best_prefix_by_test_macro_f1"), summary.get("best_prefix_test_macro_f1"))
    return summary


def build_skipped_prefix_rows(
    config: TaskConfig,
    mode: FeatureMode,
    prefix_plans: list[PrefixPlan],
    sampling_info: dict[str, Any],
    chosen_model_name: str,
    number_of_windows: int,
    number_of_files: int,
    number_of_classes: int,
    backend: Any,
    split_source: str | None,
    skip_reason: str,
    binary_mapping: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Create consistent skipped prefix rows when a task cannot run."""
    rows: list[dict[str, Any]] = []
    for plan in prefix_plans:
        rows.append(
            {
                "task_name": config.task_name,
                "task_folder": config.task_folder,
                "task_group": config.task_group,
                "target_column": config.target_column,
                "feature_mode": mode.name,
                "feature_channels": mode.channels,
                "prefix_folder": plan.folder_name,
                "prefix_requested_seconds": plan.requested_seconds,
                "prefix_requested_samples": plan.requested_samples,
                "prefix_effective_seconds": plan.effective_seconds,
                "prefix_effective_samples": plan.prefix_samples,
                "sampling_rate_hz": float(sampling_info["sample_rate_hz"]),
                "chosen_model_name": chosen_model_name,
                "backend_name": backend.name,
                "backend_version": backend.version,
                "number_of_windows_used": int(number_of_windows),
                "number_of_files_used": int(number_of_files),
                "number_of_classes": int(number_of_classes),
                "split_source": split_source,
                "status": "skipped",
                "skip_reason": skip_reason,
                "warnings": [],
                "binary_mapping": binary_mapping,
                "validation_accuracy": None,
                "validation_macro_precision": None,
                "validation_macro_recall": None,
                "validation_macro_f1": None,
                "test_accuracy": None,
                "test_macro_precision": None,
                "test_macro_recall": None,
                "test_macro_f1": None,
                "weighted_f1": None,
                "random_chance_baseline": None,
                "twice_random_threshold": None,
                "accuracy_exceeds_twice_random": None,
                "macro_f1_exceeds_random_chance": None,
                "macro_f1_vs_full_window_ratio": None,
            }
        )
    return rows


def write_skipped_mode_task(
    config: TaskConfig,
    mode: FeatureMode,
    task_dirs: dict[str, Any],
    prefix_plans: list[PrefixPlan],
    sampling_info: dict[str, Any],
    backend: Any,
    chosen_model_name: str,
    number_of_windows: int,
    number_of_files: int,
    number_of_classes: int,
    split_source: str | None,
    skip_reason: str,
    warnings: list[str],
    binary_mapping: dict[str, Any] | None,
) -> dict[str, Any]:
    """Write a fully skipped task summary for one feature mode."""
    save_binary_mapping_if_needed(task_dirs["root"], binary_mapping)
    prefix_rows = build_skipped_prefix_rows(
        config=config,
        mode=mode,
        prefix_plans=prefix_plans,
        sampling_info=sampling_info,
        chosen_model_name=chosen_model_name,
        number_of_windows=number_of_windows,
        number_of_files=number_of_files,
        number_of_classes=number_of_classes,
        backend=backend,
        split_source=split_source,
        skip_reason=skip_reason,
        binary_mapping=binary_mapping,
    )
    for plan, row in zip(prefix_plans, prefix_rows):
        write_prefix_summary(row, task_dirs["prefixes"][plan.folder_name])
    summary = {
        "task_name": config.task_name,
        "task_folder": config.task_folder,
        "task_group": config.task_group,
        "target_column": config.target_column,
        "feature_mode": mode.name,
        "feature_channels": mode.channels,
        "chosen_model_name": chosen_model_name,
        "number_of_windows_used": int(number_of_windows),
        "number_of_files_used": int(number_of_files),
        "number_of_classes": int(number_of_classes),
        "split_source": split_source,
        "status": "skipped",
        "warnings": warnings,
        "binary_mapping": binary_mapping,
        "prefix_results": prefix_rows,
        "best_prefix_by_test_macro_f1": None,
        "best_prefix_test_macro_f1": None,
        "full_window_5s_test_macro_f1": None,
        "earliest_prefix_90pct_of_full": None,
        "earliest_prefix_above_twice_random_accuracy": None,
        "earliest_prefix_macro_f1_ge_0_80": None,
    }
    comparison_rows = build_prefix_comparison_rows(config, mode, chosen_model_name, prefix_rows)
    comparison_rows.to_csv(task_dirs["root"] / "prefix_comparison.csv", index=False, encoding="utf-8-sig")
    save_json(task_dirs["root"] / "prefix_comparison.json", comparison_rows.to_dict(orient="records"))
    plot_prefix_curve(prefix_rows, "test_macro_f1", f"Test Macro F1 vs Prefix Length ({mode.name})", "Test Macro F1", task_dirs["root"] / "prefix_macro_f1_curve.png")
    plot_prefix_curve(prefix_rows, "test_accuracy", f"Test Accuracy vs Prefix Length ({mode.name})", "Test Accuracy", task_dirs["root"] / "prefix_accuracy_curve.png")
    write_text(task_dirs["root"] / "task_live_inference_summary.md", task_summary_markdown(summary))
    return summary


def prepare_task_inputs(
    config: TaskConfig,
    manifest_df: pd.DataFrame,
    dl_core_root: Path,
    baseline_root: Path,
    preferences: dict[str, str],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Prepare one task once so the same inputs, splits, and model choice are reused across both modes."""
    logger.info("")
    logger.info("Preparing shared task inputs for %s.", config.task_folder)
    chosen_model_name = choose_model_name(config, preferences)
    warnings: list[str] = []
    if config.limited_data_note:
        warnings.append(config.limited_data_note)

    task_df, prep_summary = prepare_task_dataframe(manifest_df, config, logger)
    result: dict[str, Any] = {
        "ready": False,
        "task_df": task_df,
        "file_df": None,
        "file_splits": None,
        "window_splits": None,
        "export_file_splits": None,
        "export_window_splits": None,
        "split_summary": None,
        "prep_summary": prep_summary,
        "chosen_model_name": chosen_model_name,
        "binary_mapping": prep_summary.get("binary_mapping"),
        "warnings": warnings,
        "skip_reason": None,
    }

    if task_df.empty:
        result["skip_reason"] = "no rows remained after filtering and missing-value removal"
        return result

    try:
        file_df = build_file_level_table(task_df, config.target_column, logger)
    except Exception as exc:
        result["skip_reason"] = f"file-level aggregation failed: {exc}"
        return result

    result["file_df"] = file_df
    result["number_of_files"] = int(len(file_df))
    result["number_of_windows"] = int(len(task_df))
    result["number_of_classes"] = int(file_df["target_label"].nunique())
    logger.info(
        "Task %s uses %s windows across %s files and %s classes. Chosen model: %s",
        config.task_folder,
        f"{len(task_df):,}",
        f"{len(file_df):,}",
        result["number_of_classes"],
        chosen_model_name,
    )

    if result["number_of_classes"] < config.minimum_classes:
        result["skip_reason"] = f"fewer than {config.minimum_classes} classes remained after filtering"
        return result
    if len(file_df) < 3:
        result["skip_reason"] = f"too few files ({len(file_df):,}) remain for train/val/test splitting"
        return result

    try:
        file_splits, window_splits, export_file_splits, export_window_splits, split_summary = get_or_create_splits(
            task_df=task_df,
            file_df=file_df,
            config=config,
            dl_core_root=dl_core_root,
            baseline_root=baseline_root,
            logger=logger,
        )
    except Exception as exc:
        result["skip_reason"] = f"safe file-level splitting failed: {exc}"
        return result

    result.update(
        {
            "ready": True,
            "file_splits": file_splits,
            "window_splits": window_splits,
            "export_file_splits": export_file_splits,
            "export_window_splits": export_window_splits,
            "split_summary": split_summary,
        }
    )
    return result


def build_task_overview(mode_summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the required one-row-per-task-per-mode overview table."""
    return pd.DataFrame(
        [
            {
                "task_name": summary["task_name"],
                "task_group": summary["task_group"],
                "target": summary["target_column"],
                "feature_mode": summary["feature_mode"],
                "chosen_model_name": summary["chosen_model_name"],
                "number_of_classes": summary["number_of_classes"],
                "number_of_files_used": summary["number_of_files_used"],
                "number_of_windows_used": summary["number_of_windows_used"],
                "best_prefix_by_test_macro_f1": summary.get("best_prefix_by_test_macro_f1"),
                "best_prefix_test_macro_f1": summary.get("best_prefix_test_macro_f1"),
                "full_window_5s_test_macro_f1": summary.get("full_window_5s_test_macro_f1"),
                "earliest_prefix_90pct_of_full": summary.get("earliest_prefix_90pct_of_full"),
                "earliest_prefix_above_twice_random_accuracy": summary.get("earliest_prefix_above_twice_random_accuracy"),
                "status": summary["status"],
            }
            for summary in mode_summaries
        ],
        columns=TASK_OVERVIEW_COLUMNS,
    )


def build_master_metrics(mode_summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the shared per-task-per-mode-per-prefix metrics table."""
    rows = []
    for summary in mode_summaries:
        for row in summary.get("prefix_results", []):
            rows.append(
                {
                    "task_name": row.get("task_name"),
                    "task_folder": row.get("task_folder"),
                    "task_group": row.get("task_group"),
                    "target_column": row.get("target_column"),
                    "feature_mode": row.get("feature_mode"),
                    "prefix_seconds": row.get("prefix_requested_seconds"),
                    "prefix_samples": row.get("prefix_effective_samples"),
                    "validation_accuracy": row.get("validation_accuracy"),
                    "validation_macro_precision": row.get("validation_macro_precision"),
                    "validation_macro_recall": row.get("validation_macro_recall"),
                    "validation_macro_f1": row.get("validation_macro_f1"),
                    "test_accuracy": row.get("test_accuracy"),
                    "test_macro_precision": row.get("test_macro_precision"),
                    "test_macro_recall": row.get("test_macro_recall"),
                    "test_macro_f1": row.get("test_macro_f1"),
                    "weighted_f1": row.get("weighted_f1"),
                    "random_chance_baseline": row.get("random_chance_baseline"),
                    "twice_random_threshold": row.get("twice_random_threshold"),
                    "accuracy_exceeds_twice_random": row.get("accuracy_exceeds_twice_random"),
                    "macro_f1_exceeds_random_chance": row.get("macro_f1_exceeds_random_chance"),
                    "macro_f1_vs_full_window_ratio": row.get("macro_f1_vs_full_window_ratio"),
                    "chosen_model_name": row.get("chosen_model_name"),
                    "status": row.get("status"),
                    "split_source": row.get("split_source"),
                    "number_of_windows_used": row.get("number_of_windows_used"),
                    "number_of_files_used": row.get("number_of_files_used"),
                    "number_of_classes": row.get("number_of_classes"),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["task_name", "feature_mode", "prefix_seconds"], kind="mergesort").reset_index(drop=True)


def build_feature_mode_comparison(mode_summaries: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build the required cross-mode comparison table and per-task summary records."""
    summary_lookup = {(summary["task_folder"], summary["feature_mode"]): summary for summary in mode_summaries}
    rows: list[dict[str, Any]] = []
    task_summaries: list[dict[str, Any]] = []

    for config in build_task_configs():
        full7_summary = summary_lookup.get((config.task_folder, "full7"))
        attacker4_summary = summary_lookup.get((config.task_folder, "attacker4"))
        if full7_summary is None or attacker4_summary is None:
            continue

        attacker_completed = [
            row for row in attacker4_summary.get("prefix_results", [])
            if row.get("status") != "skipped" and row.get("test_macro_f1") is not None
        ]
        strongest_attacker = None if not attacker_completed else sorted(attacker_completed, key=lambda row: (float(row["test_macro_f1"]), -float(row["prefix_requested_seconds"])), reverse=True)[0]

        task_summary = {
            "task_name": config.task_name,
            "task_folder": config.task_folder,
            "task_group": config.task_group,
            "chosen_model_name": full7_summary["chosen_model_name"],
            "strongest_attacker4_prefix": None if strongest_attacker is None else float(strongest_attacker["prefix_requested_seconds"]),
            "strongest_attacker4_test_macro_f1": None if strongest_attacker is None else float(strongest_attacker["test_macro_f1"]),
            "earliest_attacker4_prefix_above_twice_random_accuracy": attacker4_summary.get("earliest_prefix_above_twice_random_accuracy"),
            "earliest_full7_prefix_above_twice_random_accuracy": full7_summary.get("earliest_prefix_above_twice_random_accuracy"),
        }
        task_summaries.append(task_summary)

        for requested_seconds, _folder_name in PREFIX_REQUESTS:
            full7_row = next((row for row in full7_summary["prefix_results"] if np.isclose(float(row["prefix_requested_seconds"]), requested_seconds)), None)
            attacker4_row = next((row for row in attacker4_summary["prefix_results"] if np.isclose(float(row["prefix_requested_seconds"]), requested_seconds)), None)
            if full7_row is None or attacker4_row is None:
                continue

            full7_accuracy = full7_row.get("test_accuracy")
            full7_macro = full7_row.get("test_macro_f1")
            attacker4_accuracy = attacker4_row.get("test_accuracy")
            attacker4_macro = attacker4_row.get("test_macro_f1")
            rows.append(
                {
                    "task_name": config.task_name,
                    "task_group": config.task_group,
                    "prefix_seconds": float(requested_seconds),
                    "chosen_model_name": full7_summary["chosen_model_name"],
                    "full7_test_accuracy": full7_accuracy,
                    "full7_test_macro_f1": full7_macro,
                    "attacker4_test_accuracy": attacker4_accuracy,
                    "attacker4_test_macro_f1": attacker4_macro,
                    "accuracy_gap_full7_minus_attacker4": None if full7_accuracy is None or attacker4_accuracy is None else float(full7_accuracy) - float(attacker4_accuracy),
                    "macro_f1_gap_full7_minus_attacker4": None if full7_macro is None or attacker4_macro is None else float(full7_macro) - float(attacker4_macro),
                    "attacker4_accuracy_exceeds_twice_random": attacker4_row.get("accuracy_exceeds_twice_random"),
                    "attacker4_macro_f1_vs_full7_ratio": None if full7_macro in (None, 0) or attacker4_macro is None else float(attacker4_macro) / float(full7_macro),
                    **task_summary,
                }
            )

    comparison_df = pd.DataFrame(rows, columns=FEATURE_MODE_COMPARISON_COLUMNS)
    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values(["task_name", "prefix_seconds"], kind="mergesort").reset_index(drop=True)
    return comparison_df, task_summaries


def plot_feature_mode_gap_by_task(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Plot full-window macro-F1 gaps between full7 and attacker4 across tasks."""
    usable = comparison_df.loc[np.isclose(comparison_df["prefix_seconds"], 5.0)].copy() if not comparison_df.empty else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(12, 6))
    if usable.empty or usable["macro_f1_gap_full7_minus_attacker4"].dropna().empty:
        ax.text(0.5, 0.5, "No completed cross-mode comparisons", ha="center", va="center", transform=ax.transAxes)
    else:
        usable = usable.sort_values("macro_f1_gap_full7_minus_attacker4", ascending=False, kind="mergesort").reset_index(drop=True)
        x_positions = np.arange(len(usable), dtype=float)
        ax.bar(x_positions, usable["macro_f1_gap_full7_minus_attacker4"].fillna(0.0), color="#9A3412")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(usable["task_name"], rotation=45, ha="right")
        ax.set_ylabel("Macro F1 Gap (full7 - attacker4)")
        ax.set_title("Feature-Mode Macro F1 Gap by Task at Full-Window Reference")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attacker_vs_full7_prefix_curves(mode_summaries: list[dict[str, Any]], output_path: Path) -> None:
    """Plot shared task-by-task prefix curves comparing full7 and attacker4."""
    task_lookup = {(summary["task_folder"], summary["feature_mode"]): summary for summary in mode_summaries}
    configs = build_task_configs()
    n_tasks = len(configs)
    n_cols = 3
    n_rows = int(np.ceil(n_tasks / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.8 * n_rows), squeeze=False)
    color_map = {"full7": "#0A6C74", "attacker4": "#9A3412"}

    for index, config in enumerate(configs):
        ax = axes[index // n_cols][index % n_cols]
        plotted_any = False
        for mode_name in ["full7", "attacker4"]:
            summary = task_lookup.get((config.task_folder, mode_name))
            if summary is None:
                continue
            usable = [row for row in summary.get("prefix_results", []) if row.get("status") != "skipped" and row.get("test_macro_f1") is not None]
            if not usable:
                continue
            usable = sorted(usable, key=lambda row: float(row["prefix_requested_seconds"]))
            x_values = [float(row["prefix_requested_seconds"]) for row in usable]
            y_values = [float(row["test_macro_f1"]) for row in usable]
            ax.plot(x_values, y_values, marker="o", linewidth=2.0, color=color_map[mode_name], label=mode_name)
            plotted_any = True

        if not plotted_any:
            ax.text(0.5, 0.5, "No completed prefixes", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(config.task_folder)
        ax.set_xlabel("Prefix Length (seconds)")
        ax.set_ylabel("Test Macro F1")
        ax.set_ylim(0.0, 1.05)
        ax.set_xticks([1.0, 2.0, 3.0, 5.0])
        ax.grid(alpha=0.25)
        if plotted_any:
            ax.legend()

    for index in range(n_tasks, n_rows * n_cols):
        axes[index // n_cols][index % n_cols].axis("off")

    fig.suptitle("Attacker4 vs Full7 Prefix Curves by Task", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def best_prefix_result(mode_summaries: list[dict[str, Any]], feature_mode: str, seconds: float) -> dict[str, Any] | None:
    """Find the strongest completed task at a given prefix for one feature mode."""
    rows = [
        row
        for summary in mode_summaries
        if summary.get("feature_mode") == feature_mode
        for row in summary.get("prefix_results", [])
        if row.get("status") != "skipped"
        and row.get("test_macro_f1") is not None
        and np.isclose(float(row["prefix_requested_seconds"]), seconds)
    ]
    if not rows:
        return None
    return sorted(rows, key=lambda row: (float(row["test_macro_f1"]), float(row["test_accuracy"] or 0.0)), reverse=True)[0]


def best_full_window_result(mode_summaries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find the strongest completed full-window task across both feature modes."""
    rows = [
        row
        for summary in mode_summaries
        for row in summary.get("prefix_results", [])
        if row.get("status") != "skipped"
        and row.get("test_macro_f1") is not None
        and np.isclose(float(row["prefix_requested_seconds"]), 5.0)
    ]
    if not rows:
        return None
    return sorted(rows, key=lambda row: (float(row["test_macro_f1"]), float(row["test_accuracy"] or 0.0)), reverse=True)[0]


def mean_primary_full_window_gap(comparison_df: pd.DataFrame) -> float | None:
    """Compute the mean full-window macro-F1 gap across completed primary tasks."""
    if comparison_df.empty:
        return None
    usable = comparison_df.loc[np.isclose(comparison_df["prefix_seconds"], 5.0) & comparison_df["task_group"].eq("primary") & comparison_df["macro_f1_gap_full7_minus_attacker4"].notna()]
    if usable.empty:
        return None
    return float(usable["macro_f1_gap_full7_minus_attacker4"].mean())


def write_suite_report(summary: dict[str, Any], comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Write the top-level publication-ready live-prefix report."""
    mode_summaries = summary["mode_summaries"]
    logical_tasks = build_task_configs()
    by_mode = {(item["task_folder"], item["feature_mode"]): item for item in mode_summaries}

    highly_inferable: list[str] = []
    sharply_degrading: list[str] = []
    limited_tasks: list[str] = []
    attacker4_strong: list[str] = []

    for config in logical_tasks:
        full7_summary = by_mode.get((config.task_folder, "full7"))
        attacker4_summary = by_mode.get((config.task_folder, "attacker4"))
        if full7_summary and full7_summary.get("earliest_prefix_90pct_of_full") is not None and float(full7_summary["earliest_prefix_90pct_of_full"]) <= 2.0:
            highly_inferable.append(config.task_folder)
        if full7_summary:
            one_second = next((row for row in full7_summary.get("prefix_results", []) if np.isclose(float(row["prefix_requested_seconds"]), 1.0)), None)
            if one_second and one_second.get("macro_f1_vs_full_window_ratio") is not None and float(one_second["macro_f1_vs_full_window_ratio"]) < 0.70:
                sharply_degrading.append(config.task_folder)
        if attacker4_summary and attacker4_summary.get("best_prefix_test_macro_f1") is not None and float(attacker4_summary["best_prefix_test_macro_f1"]) >= 0.80:
            attacker4_strong.append(config.task_folder)
        if config.task_group == "exploratory":
            limited_tasks.append(config.task_folder)
        elif full7_summary and full7_summary.get("status") == "skipped":
            limited_tasks.append(config.task_folder)
        elif full7_summary and full7_summary.get("number_of_files_used", 0) < 20:
            limited_tasks.append(config.task_folder)

    mean_gap = mean_primary_full_window_gap(comparison_df)
    lines = [
        "# DL Live Prefix Suite Summary",
        "",
        "This suite evaluates early/live prefix inference for Objective 3: how much task or attribute information can be inferred from only the beginning of each active-phase raw power window.",
        "",
        "## Purpose",
        "",
        "- The `full7` mode represents a practical monitoring / inference system using seven channels.",
        "- The `attacker4` mode represents a cleaner RAPL-only attacker / security model using four power channels only.",
        "- `terminated_early=True` is treated as an intentional fixed-runtime design choice, not an error.",
        "- The full-window reference inside this suite is the requested 5.0-second prefix, clipped to the saved window length when necessary.",
        "",
        "## Scope",
        "",
        f"- Logical tasks configured: {len(logical_tasks)}",
        f"- Mode/task evaluations attempted: {summary['tasks_attempted']}",
        f"- Mode/task evaluations completed: {summary['tasks_completed']}",
        f"- Mode/task evaluations skipped: {summary['tasks_skipped']}",
        "- Prefix lengths tested: " + ", ".join(f"{plan['requested_seconds']:.1f}s" for plan in summary["prefix_plans"]),
        f"- Effective available window length: {summary['sampling']['effective_window_seconds']:.4f}s",
        "",
        "## Task Groups",
        "",
        f"- Primary: {', '.join(config.task_folder for config in logical_tasks if config.task_group == 'primary')}",
        f"- Secondary: {', '.join(config.task_folder for config in logical_tasks if config.task_group == 'secondary')}",
        f"- Exploratory: {', '.join(config.task_folder for config in logical_tasks if config.task_group == 'exploratory')}",
        "",
        "## Interpretation Notes",
        "",
        f"- Tasks that remain highly inferable with short prefixes in `full7`: {', '.join(highly_inferable) if highly_inferable else 'none'}.",
        f"- Tasks where `attacker4` still reaches strong macro F1 (>= 0.80 at at least one prefix): {', '.join(attacker4_strong) if attacker4_strong else 'none'}.",
        f"- Tasks that degrade sharply with less observation time: {', '.join(sharply_degrading) if sharply_degrading else 'none'}.",
        f"- Tasks too limited for strong claims: {', '.join(sorted(set(limited_tasks))) if limited_tasks else 'none'}.",
        f"- Mean full-window macro F1 gap (full7 - attacker4) across completed primary tasks: {'n/a' if mean_gap is None else f'{mean_gap:.4f}'}.",
    ]
    if attacker4_strong:
        lines.append("- Attacker4 remains strong enough on at least some primary tasks to support a concrete privacy/security risk discussion.")
    else:
        lines.append("- Attacker4 did not remain strong on the completed primary tasks, so the privacy/security claim should be framed conservatively.")
    write_text(output_path, "\n".join(lines))


def print_console_summary(summary: dict[str, Any], comparison_df: pd.DataFrame) -> None:
    """Print the concise end-of-run summary requested by the user."""
    strongest_full7_1s = best_prefix_result(summary["mode_summaries"], "full7", 1.0)
    strongest_attacker4_1s = best_prefix_result(summary["mode_summaries"], "attacker4", 1.0)
    strongest_full_window = best_full_window_result(summary["mode_summaries"])
    mean_gap = mean_primary_full_window_gap(comparison_df)

    print("")
    print("DL live-prefix suite complete")
    print(f"Tasks attempted: {summary['tasks_attempted']}")
    print(f"Tasks completed: {summary['tasks_completed']}")
    print(f"Tasks skipped: {summary['tasks_skipped']}")
    print(f"Output root: {summary['suite_root']}")
    print("Strongest task at 1s for full7 by test macro F1: none" if strongest_full7_1s is None else f"Strongest task at 1s for full7 by test macro F1: {strongest_full7_1s['task_folder']} | {strongest_full7_1s['chosen_model_name']} | macro F1={strongest_full7_1s['test_macro_f1']:.4f}")
    print("Strongest task at 1s for attacker4 by test macro F1: none" if strongest_attacker4_1s is None else f"Strongest task at 1s for attacker4 by test macro F1: {strongest_attacker4_1s['task_folder']} | {strongest_attacker4_1s['chosen_model_name']} | macro F1={strongest_attacker4_1s['test_macro_f1']:.4f}")
    print("Strongest task overall by full-window 5s test macro F1: none" if strongest_full_window is None else f"Strongest task overall by full-window 5s test macro F1: {strongest_full_window['task_folder']} | {strongest_full_window['feature_mode']} | {strongest_full_window['chosen_model_name']} | macro F1={strongest_full_window['test_macro_f1']:.4f}")
    print("Mean macro F1 gap between full7 and attacker4 across completed primary tasks: n/a" if mean_gap is None else f"Mean macro F1 gap between full7 and attacker4 across completed primary tasks: {mean_gap:.4f}")


def main() -> None:
    """Run the full Objective-3 live-prefix privacy-risk DL suite."""
    ensure_split_fractions()

    sequences_npz = Path(SEQUENCES_NPZ)
    manifest_csv = Path(MANIFEST_CSV)
    channels_json = Path(CHANNELS_JSON)
    dl_core_root = Path(DL_CORE_ROOT)
    baseline_root = Path(BASELINE_SUITE_ROOT)
    output_root = Path(OUTPUT_ROOT)

    dirs = setup_output_structure(output_root)
    logger = setup_logger(dirs["logs"] / LOG_FILENAME)
    logger.info("Starting DL live-prefix suite.")
    logger.info("Output root: %s", output_root)
    logger.info("DL_Core root: %s", dl_core_root)
    logger.info("Baseline suite root: %s", baseline_root)

    backend = select_backend(logger)
    set_global_determinism(CORE.RANDOM_STATE, backend)

    x_sequences, manifest_df, raw_channel_inventory, alignment = load_sequence_dataset(sequences_npz, manifest_csv, channels_json, logger)
    sampling_info = infer_sampling_metadata(manifest_df, x_sequences)
    alignment["sampling"] = sampling_info
    save_shared_context(dirs["shared"], manifest_df, raw_channel_inventory, alignment, sampling_info)

    prefix_plans = build_prefix_plans(sampling_info, logger)
    model_preferences = load_model_preferences(dl_core_root)

    mode_summaries: list[dict[str, Any]] = []
    logical_task_records: list[dict[str, Any]] = []

    for config in build_task_configs():
        prepared = prepare_task_inputs(config, manifest_df, dl_core_root, baseline_root, model_preferences, logger)
        logical_task_records.append(
            {
                "task_name": config.task_name,
                "task_folder": config.task_folder,
                "task_group": config.task_group,
                "target_column": config.target_column,
                "chosen_model_name": prepared["chosen_model_name"],
                "binary_mapping": prepared.get("binary_mapping"),
                "warnings": prepared.get("warnings", []),
                "ready": prepared["ready"],
                "skip_reason": prepared.get("skip_reason"),
            }
        )

        for mode in FEATURE_MODES:
            task_dirs = dirs["modes"][mode.name]["tasks"][config.task_folder]
            if not prepared["ready"]:
                logger.warning("Skipping %s | %s: %s", config.task_folder, mode.name, prepared["skip_reason"])
                summary = write_skipped_mode_task(
                    config=config,
                    mode=mode,
                    task_dirs=task_dirs,
                    prefix_plans=prefix_plans,
                    sampling_info=sampling_info,
                    backend=backend,
                    chosen_model_name=prepared["chosen_model_name"],
                    number_of_windows=len(prepared["task_df"]),
                    number_of_files=0 if prepared.get("file_df") is None else len(prepared["file_df"]),
                    number_of_classes=0 if prepared.get("file_df") is None else int(prepared["file_df"]["target_label"].nunique()),
                    split_source=None if prepared.get("split_summary") is None else prepared["split_summary"].get("split_source"),
                    skip_reason=prepared["skip_reason"],
                    warnings=prepared.get("warnings", []),
                    binary_mapping=prepared.get("binary_mapping"),
                )
            else:
                summary = run_mode_task(
                    config=config,
                    mode=mode,
                    task_dirs=task_dirs,
                    x_sequences=x_sequences,
                    task_df=prepared["task_df"],
                    file_df=prepared["file_df"],
                    file_splits=prepared["file_splits"],
                    window_splits=prepared["window_splits"],
                    export_file_splits=prepared["export_file_splits"],
                    export_window_splits=prepared["export_window_splits"],
                    split_summary=prepared["split_summary"],
                    chosen_model_name=prepared["chosen_model_name"],
                    prefix_plans=prefix_plans,
                    sampling_info=sampling_info,
                    backend=backend,
                    binary_mapping=prepared.get("binary_mapping"),
                    logger=logger,
                )
            mode_summaries.append(summary)

    task_overview = build_task_overview(mode_summaries)
    task_overview.to_csv(dirs["shared"] / SHARED_OVERVIEW_CSV, index=False, encoding="utf-8-sig")

    master_metrics = build_master_metrics(mode_summaries)
    master_metrics.to_csv(dirs["shared"] / SHARED_MASTER_METRICS_CSV, index=False, encoding="utf-8-sig")

    feature_mode_comparison_df, feature_mode_task_summaries = build_feature_mode_comparison(mode_summaries)
    feature_mode_comparison_df.to_csv(dirs["shared"] / FEATURE_MODE_COMPARISON_CSV, index=False, encoding="utf-8-sig")
    save_json(dirs["shared"] / FEATURE_MODE_COMPARISON_JSON, feature_mode_comparison_df.to_dict(orient="records"))
    plot_feature_mode_gap_by_task(feature_mode_comparison_df, dirs["shared"] / "feature_mode_gap_by_task.png")
    plot_attacker_vs_full7_prefix_curves(mode_summaries, dirs["shared"] / "attacker_vs_full7_prefix_curves.png")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "suite_root": str(dirs["suite_root"]),
        "tasks_attempted": len(mode_summaries),
        "tasks_completed": sum(item["status"] != "skipped" for item in mode_summaries),
        "tasks_skipped": sum(item["status"] == "skipped" for item in mode_summaries),
        "logical_tasks": logical_task_records,
        "mode_summaries": mode_summaries,
        "feature_mode_task_summaries": feature_mode_task_summaries,
        "sampling": sampling_info,
        "prefix_plans": [
            {
                "requested_seconds": plan.requested_seconds,
                "folder_name": plan.folder_name,
                "requested_samples": plan.requested_samples,
                "prefix_samples": plan.prefix_samples,
                "effective_seconds": plan.effective_seconds,
                "was_clipped": plan.was_clipped,
            }
            for plan in prefix_plans
        ],
    }
    save_json(dirs["shared"] / SHARED_SUMMARY_JSON, summary)
    write_suite_report(summary, feature_mode_comparison_df, dirs["suite_root"] / TOP_LEVEL_REPORT_MD)
    print_console_summary(summary, feature_mode_comparison_df)


if __name__ == "__main__":
    main()
