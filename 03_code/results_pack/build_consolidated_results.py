#!/usr/bin/env python3
"""Build the final thesis-ready results pack from existing experiment outputs."""

from __future__ import annotations

# VIDEORAPL_STATIC_HELP_GUARD
import sys
if any(argument in {'-h', '--help'} for argument in sys.argv[1:]):
    print('Build consolidated tables and figures from existing baseline, deep-learning, and live-prefix results; outputs go to 02_results/consolidated.')
    raise SystemExit(0)

import json
import logging
import os
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================================
# CONFIG
# ============================================================================

CODE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(
    os.environ.get("VIDEORAPL_RESULTS_ROOT", CODE_ROOT / ".." / "02_results")
).expanduser().resolve()
BASELINE_ROOT = RESULTS_ROOT / "baseline"
DL_CORE_ROOT = RESULTS_ROOT / "deep_learning"
LIVE_PREFIX_ROOT = RESULTS_ROOT / "live_prefix"
OUTPUT_ROOT = RESULTS_ROOT / "consolidated"

OUTPUT_DIRS = {
    "logs": OUTPUT_ROOT / "logs",
    "tables": OUTPUT_ROOT / "tables",
    "figures": OUTPUT_ROOT / "figures",
    "reports": OUTPUT_ROOT / "reports",
    "selected_tasks": OUTPUT_ROOT / "selected_tasks",
}

MAIN_TASKS = [
    "workload",
    "ffmpeg_task_type",
    "ffmpeg_decode_codec",
    "ffmpeg_resolution",
    "vlc_resolution",
]
SECONDARY_TASKS = [
    "ffmpeg_encode_codec",
    "ffmpeg_transcode_codec",
]
EXPLORATORY_TASKS = [
    "youtube_resolution",
    "video_vs_baseline",
]

TASK_ORDER = MAIN_TASKS + SECONDARY_TASKS + EXPLORATORY_TASKS
TASK_ORDER_INDEX = {task_id: idx for idx, task_id in enumerate(TASK_ORDER)}

TASK_METADATA = {
    "workload": {
        "folder": "task_workload_all",
        "group": "main",
        "label": "Workload",
        "aliases": [
            "workload classification on all data",
            "workload classification",
            "task workload all",
        ],
    },
    "ffmpeg_task_type": {
        "folder": "task_ffmpeg_task_type",
        "group": "main",
        "label": "FFmpeg Task Type",
        "aliases": [
            "ffmpeg task type classification",
            "ffmpeg tasktype classification",
            "ffmpeg task type",
            "task ffmpeg task type",
        ],
    },
    "ffmpeg_decode_codec": {
        "folder": "task_ffmpeg_decode_codec",
        "group": "main",
        "label": "FFmpeg Decode Codec",
        "aliases": [
            "ffmpeg decoding codec classification",
            "ffmpeg decode codec classification",
            "ffmpeg decoding codec",
            "ffmpeg decode codec",
            "task ffmpeg decode codec",
        ],
    },
    "ffmpeg_encode_codec": {
        "folder": "task_ffmpeg_encode_codec",
        "group": "secondary",
        "label": "FFmpeg Encode Codec",
        "aliases": [
            "ffmpeg encoding codec classification",
            "ffmpeg encode codec classification",
            "ffmpeg encoding codec",
            "ffmpeg encode codec",
            "task ffmpeg encode codec",
        ],
    },
    "ffmpeg_transcode_codec": {
        "folder": "task_ffmpeg_transcode_target",
        "group": "secondary",
        "label": "FFmpeg Transcode Codec",
        "aliases": [
            "ffmpeg transcoding target codec classification",
            "ffmpeg transcoding target codec",
            "ffmpeg transcoding targetcodec classification",
            "ffmpeg transcoding targetcodec",
            "ffmpeg transcode codec classification",
            "ffmpeg transcode codec",
            "task ffmpeg transcode codec",
        ],
    },
    "ffmpeg_resolution": {
        "folder": "task_ffmpeg_resolution",
        "group": "main",
        "label": "FFmpeg Resolution",
        "aliases": [
            "ffmpeg resolution classification",
            "ffmpeg resolution",
            "task ffmpeg resolution",
        ],
    },
    "vlc_resolution": {
        "folder": "task_vlc_resolution",
        "group": "main",
        "label": "VLC Resolution",
        "aliases": [
            "vlc only resolution classification",
            "vlc resolution classification",
            "vlc only resolution",
            "vlc resolution",
            "task vlc resolution",
        ],
    },
    "youtube_resolution": {
        "folder": "task_youtube_resolution",
        "group": "exploratory",
        "label": "YouTube Resolution",
        "aliases": [
            "youtube only resolution classification",
            "youtube resolution classification",
            "youtube only resolution",
            "youtube resolution",
            "task youtube resolution",
        ],
    },
    "video_vs_baseline": {
        "folder": "task_video_vs_baseline",
        "group": "exploratory",
        "label": "Video vs Baseline",
        "aliases": [
            "binary video vs baseline classification",
            "video vs baseline classification",
            "video vs baseline",
            "binary video vs baseline",
            "task video vs baseline",
        ],
    },
}

FOLDER_TO_TASK = {
    meta["folder"]: task_id for task_id, meta in TASK_METADATA.items()
}

PLOT_COLORS = {
    "baseline": "#1f77b4",
    "dl_core": "#ff7f0e",
    "full7": "#2ca02c",
    "attacker4": "#d62728",
    "neutral": "#7f7f7f",
}


def ensure_output_dirs() -> None:
    for path in OUTPUT_DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def configure_logging() -> logging.Logger:
    log_path = OUTPUT_DIRS["logs"] / "final_results_pack_log.txt"
    logger = logging.getLogger("final_results_pack")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.info("Logging initialized at %s", log_path)
    return logger


def read_csv_safe(path: Path, logger: logging.Logger) -> pd.DataFrame:
    if not path.exists():
        logger.warning("Missing CSV file: %s", path)
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        logger.info("Loaded CSV (%d rows, %d cols): %s", len(df), len(df.columns), path)
        return df
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Failed to read CSV %s: %s", path, exc)
        return pd.DataFrame()


def read_json_safe(path: Path, logger: logging.Logger) -> dict[str, Any]:
    if not path.exists():
        logger.warning("Missing JSON file: %s", path)
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        logger.info("Loaded JSON: %s", path)
        return data
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Failed to read JSON %s: %s", path, exc)
        return {}


def read_first_csv(paths: list[Path], logger: logging.Logger) -> tuple[pd.DataFrame, Path | None]:
    for path in paths:
        df = read_csv_safe(path, logger)
        if not df.empty:
            return df, path
    return pd.DataFrame(), None


def read_first_json(paths: list[Path], logger: logging.Logger) -> tuple[dict[str, Any], Path | None]:
    for path in paths:
        data = read_json_safe(path, logger)
        if data:
            return data, path
    return {}, None


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def first_non_empty(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        if str(value).strip() == "":
            continue
        return value
    return None


def safe_float(value: Any) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.number)):
        try:
            return float(value)
        except Exception:
            return np.nan
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def safe_int(value: Any) -> float:
    number = safe_float(value)
    return np.nan if np.isnan(number) else int(round(number))


def safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def canonical_task_id(
    task_name: Any = None,
    task_folder: Any = None,
    target_column: Any = None,
) -> str | None:
    folder = normalize_text(task_folder)
    if folder:
        for known_folder, task_id in FOLDER_TO_TASK.items():
            if folder == normalize_text(known_folder):
                return task_id

    text = " ".join(
        part
        for part in [
            normalize_text(task_name),
            normalize_text(task_folder),
            normalize_text(target_column),
        ]
        if part
    )

    for task_id, meta in TASK_METADATA.items():
        for alias in meta["aliases"]:
            if normalize_text(alias) in text:
                return task_id

    if "video" in text and "baseline" in text:
        return "video_vs_baseline"
    if "workload" in text:
        return "workload"
    if "ffmpeg" in text and "task type" in text:
        return "ffmpeg_task_type"
    if "ffmpeg" in text and "decode" in text and "codec" in text:
        return "ffmpeg_decode_codec"
    if "ffmpeg" in text and "encode" in text and "codec" in text:
        return "ffmpeg_encode_codec"
    if "ffmpeg" in text and ("transcode" in text or "transcoding" in text):
        return "ffmpeg_transcode_codec"
    if "ffmpeg" in text and "resolution" in text:
        return "ffmpeg_resolution"
    if "vlc" in text and "resolution" in text:
        return "vlc_resolution"
    if "youtube" in text and "resolution" in text:
        return "youtube_resolution"
    return None


def task_group(task_id: str) -> str:
    return TASK_METADATA[task_id]["group"]


def task_label(task_id: str) -> str:
    return TASK_METADATA[task_id]["label"]


def task_folder(task_id: str) -> str:
    return TASK_METADATA[task_id]["folder"]


def worst_status(statuses: list[str]) -> str:
    ranking = {
        "failed": 5,
        "error": 5,
        "missing": 4,
        "partial": 3,
        "warning": 2,
        "completed": 1,
    }
    cleaned = [str(status).strip().lower() for status in statuses if first_non_empty(status) is not None]
    if not cleaned:
        return "missing"
    return max(cleaned, key=lambda item: ranking.get(item, 0))


def compare_stages(baseline_f1: float, dl_f1: float) -> str:
    if np.isnan(baseline_f1) and np.isnan(dl_f1):
        return "unavailable"
    if np.isnan(baseline_f1):
        return "dl_core_only"
    if np.isnan(dl_f1):
        return "baseline_only"
    if np.isclose(baseline_f1, dl_f1, atol=1e-9):
        return "tie"
    return "baseline" if baseline_f1 > dl_f1 else "dl_core"


def score_strength(score: float) -> str:
    if np.isnan(score):
        return "unavailable"
    if score >= 0.90:
        return "very strong"
    if score >= 0.75:
        return "strong"
    if score >= 0.60:
        return "meaningful"
    if score >= 0.40:
        return "moderate"
    return "limited"


def fmt_metric(value: Any, digits: int = 4) -> str:
    number = safe_float(value)
    return "N/A" if np.isnan(number) else f"{number:.{digits}f}"


def fmt_prefix(value: Any) -> str:
    number = safe_float(value)
    return "N/A" if np.isnan(number) else f"{number:.1f}s"


def wrap_label(label: str, width: int = 16) -> str:
    return "\n".join(textwrap.wrap(label, width=width))


def save_dataframe(df: pd.DataFrame, path: Path, logger: logging.Logger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    logger.info("Created table: %s", path)


def save_text(text: str, path: Path, logger: logging.Logger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    logger.info("Created report: %s", path)


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
            "font.size": 10,
        }
    )


def save_figure(fig: plt.Figure, path: Path, logger: logging.Logger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Created figure: %s", path)


def coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    cleaned = df.copy()
    for column in columns:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    return cleaned


def load_classic_stage(
    stage_name: str,
    overview_paths: list[Path],
    summary_paths: list[Path],
    logger: logging.Logger,
) -> dict[str, dict[str, Any]]:
    overview_df, overview_path = read_first_csv(overview_paths, logger)
    summary_json, summary_path = read_first_json(summary_paths, logger)
    records: dict[str, dict[str, Any]] = {}

    if overview_path:
        logger.info("%s overview source: %s", stage_name, overview_path)
    if summary_path:
        logger.info("%s summary source: %s", stage_name, summary_path)

    if not overview_df.empty:
        for row in overview_df.to_dict(orient="records"):
            task_id = canonical_task_id(
                task_name=row.get("task_name"),
                task_folder=row.get("task_folder"),
                target_column=first_non_empty(row.get("target_column"), row.get("target")),
            )
            if not task_id:
                logger.warning("%s: could not map overview task row %s", stage_name, row)
                continue
            records.setdefault(task_id, {})
            records[task_id].update(
                {
                    "task_id": task_id,
                    "task_name": task_id,
                    "task_label": task_label(task_id),
                    "task_group": task_group(task_id),
                    "task_folder": first_non_empty(row.get("task_folder"), task_folder(task_id)),
                    "target_column": first_non_empty(row.get("target"), row.get("target_column")),
                    "best_model_name": row.get("best_model_name"),
                    "best_validation_macro_f1": safe_float(row.get("best_validation_macro_f1")),
                    "best_test_macro_f1": safe_float(row.get("best_test_macro_f1")),
                    "number_of_windows_used": safe_int(row.get("number_of_windows_used")),
                    "number_of_files_used": safe_int(row.get("number_of_files_used")),
                    "number_of_classes": safe_int(row.get("number_of_classes")),
                    "status": first_non_empty(row.get("status"), "missing"),
                    "source_task_name": row.get("task_name"),
                }
            )

    for item in summary_json.get("tasks", []):
        task_id = canonical_task_id(
            task_name=item.get("task_name"),
            task_folder=item.get("task_folder"),
            target_column=item.get("target_column"),
        )
        if not task_id:
            logger.warning("%s: could not map summary task item %s", stage_name, item)
            continue
        records.setdefault(task_id, {})
        existing = records[task_id]
        existing.update(
            {
                "task_id": task_id,
                "task_name": task_id,
                "task_label": task_label(task_id),
                "task_group": task_group(task_id),
                "task_folder": first_non_empty(item.get("task_folder"), existing.get("task_folder"), task_folder(task_id)),
                "target_column": first_non_empty(item.get("target_column"), existing.get("target_column")),
                "best_model_name": first_non_empty(item.get("best_model_name"), existing.get("best_model_name")),
                "best_validation_macro_f1": first_non_empty(
                    safe_float(item.get("best_validation_macro_f1")),
                    existing.get("best_validation_macro_f1"),
                ),
                "best_test_macro_f1": first_non_empty(
                    safe_float(item.get("best_test_macro_f1")),
                    existing.get("best_test_macro_f1"),
                ),
                "number_of_windows_used": first_non_empty(
                    safe_int(item.get("windows_used")),
                    safe_int(item.get("number_of_windows_used")),
                    existing.get("number_of_windows_used"),
                ),
                "number_of_files_used": first_non_empty(
                    safe_int(item.get("files_used")),
                    safe_int(item.get("number_of_files_used")),
                    existing.get("number_of_files_used"),
                ),
                "number_of_classes": first_non_empty(
                    safe_int(item.get("number_of_classes")),
                    existing.get("number_of_classes"),
                ),
                "status": first_non_empty(item.get("status"), existing.get("status"), "missing"),
                "source_task_name": first_non_empty(item.get("task_name"), existing.get("source_task_name")),
            }
        )

    logger.info("%s tasks loaded: %d", stage_name, len(records))
    return records


def scan_live_prefix_task_folders(root: Path, logger: logging.Logger) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    for mode_dir in sorted(root.glob("mode_*")):
        feature_mode = mode_dir.name.replace("mode_", "").strip().lower()
        for task_dir in sorted(mode_dir.glob("task_*")):
            comparison_path = task_dir / "prefix_comparison.csv"
            if comparison_path.exists():
                df = read_csv_safe(comparison_path, logger)
                if not df.empty:
                    if "feature_mode" not in df.columns:
                        df["feature_mode"] = feature_mode
                    if "task_folder" not in df.columns:
                        df["task_folder"] = task_dir.name
                    rows.append(df)
                continue

            summary_rows: list[dict[str, Any]] = []
            for prefix_summary_path in sorted(task_dir.glob("prefix_*/reports/prefix_summary.json")):
                item = read_json_safe(prefix_summary_path, logger)
                if item:
                    item["task_folder"] = task_dir.name
                    item["feature_mode"] = feature_mode
                    summary_rows.append(item)
            if summary_rows:
                rows.append(pd.DataFrame(summary_rows))

    if not rows:
        logger.warning("No live-prefix task-folder fallbacks were available under %s", root)
        return pd.DataFrame()

    combined = pd.concat(rows, ignore_index=True, sort=False)
    logger.info("Scanned live-prefix fallback data: %d rows", len(combined))
    return combined


def clean_live_master(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    if df.empty:
        return df

    cleaned = df.copy()
    if "task_folder" not in cleaned.columns:
        cleaned["task_folder"] = np.nan

    cleaned["task_id"] = cleaned.apply(
        lambda row: canonical_task_id(
            task_name=row.get("task_name"),
            task_folder=row.get("task_folder"),
            target_column=first_non_empty(row.get("target_column"), row.get("target")),
        ),
        axis=1,
    )
    unknown_rows = cleaned["task_id"].isna().sum()
    if unknown_rows:
        logger.warning("Dropping %d live-prefix rows with unmapped task names", unknown_rows)
        cleaned = cleaned[cleaned["task_id"].notna()].copy()

    numeric_columns = [
        "prefix_seconds",
        "prefix_samples",
        "validation_accuracy",
        "validation_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "weighted_f1",
        "random_chance_baseline",
        "twice_random_threshold",
        "macro_f1_vs_full_window_ratio",
        "number_of_windows_used",
        "number_of_files_used",
        "number_of_classes",
    ]
    cleaned = coerce_numeric_columns(cleaned, numeric_columns)

    if "accuracy_exceeds_twice_random" in cleaned.columns:
        cleaned["accuracy_exceeds_twice_random"] = cleaned["accuracy_exceeds_twice_random"].map(safe_bool)
    else:
        cleaned["accuracy_exceeds_twice_random"] = False

    if "feature_mode" in cleaned.columns:
        cleaned["feature_mode"] = cleaned["feature_mode"].astype(str).str.strip().str.lower()
    else:
        cleaned["feature_mode"] = ""
    cleaned["task_name"] = cleaned["task_id"]
    cleaned["task_group"] = cleaned["task_id"].map(task_group)
    cleaned["task_label"] = cleaned["task_id"].map(task_label)
    cleaned["task_folder"] = cleaned["task_folder"].fillna(cleaned["task_id"].map(task_folder))
    if "status" in cleaned.columns:
        cleaned["status"] = cleaned["status"].fillna("missing")
    else:
        cleaned["status"] = "missing"
    cleaned = cleaned.sort_values(
        ["task_id", "feature_mode", "prefix_seconds", "test_macro_f1"],
        ascending=[True, True, True, False],
    )
    cleaned = cleaned.drop_duplicates(
        subset=["task_id", "feature_mode", "prefix_seconds"], keep="first"
    ).reset_index(drop=True)

    logger.info("Live-prefix master metrics cleaned: %d rows", len(cleaned))
    return cleaned


def clean_live_mode_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    cleaned = df.copy()
    cleaned["task_id"] = cleaned.apply(
        lambda row: canonical_task_id(
            task_name=row.get("task_name"),
            task_folder=row.get("task_folder"),
            target_column=first_non_empty(row.get("target_column"), row.get("target")),
        ),
        axis=1,
    )
    cleaned = cleaned[cleaned["task_id"].notna()].copy()
    cleaned["feature_mode"] = cleaned["feature_mode"].astype(str).str.strip().str.lower()
    cleaned["task_name"] = cleaned["task_id"]
    cleaned["task_group"] = cleaned["task_id"].map(task_group)
    cleaned["task_label"] = cleaned["task_id"].map(task_label)
    numeric_columns = [
        "number_of_windows_used",
        "number_of_files_used",
        "number_of_classes",
        "best_prefix_by_test_macro_f1",
        "best_prefix_test_macro_f1",
        "full_window_5s_test_macro_f1",
        "earliest_prefix_90pct_of_full",
        "earliest_prefix_above_twice_random_accuracy",
    ]
    return coerce_numeric_columns(cleaned, numeric_columns)


def build_live_aux_tables(summary_json: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    logical_tasks_df = pd.DataFrame(summary_json.get("logical_tasks", []))
    mode_summaries_df = pd.DataFrame(summary_json.get("mode_summaries", []))

    if not logical_tasks_df.empty:
        logical_tasks_df["task_id"] = logical_tasks_df.apply(
            lambda row: canonical_task_id(
                task_name=row.get("task_name"),
                task_folder=row.get("task_folder"),
                target_column=row.get("target_column"),
            ),
            axis=1,
        )
        logical_tasks_df = logical_tasks_df[logical_tasks_df["task_id"].notna()].copy()
        logical_tasks_df["task_name"] = logical_tasks_df["task_id"]
        logical_tasks_df["task_group"] = logical_tasks_df["task_id"].map(task_group)
        logical_tasks_df["task_label"] = logical_tasks_df["task_id"].map(task_label)

    mode_summaries_df = clean_live_mode_summary(mode_summaries_df)
    return logical_tasks_df, mode_summaries_df


def summarize_live_modes(
    master_df: pd.DataFrame,
    summary_mode_df: pd.DataFrame,
    overview_df: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "task_name",
        "task_id",
        "task_label",
        "task_group",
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
    if master_df.empty and summary_mode_df.empty and overview_df.empty:
        return pd.DataFrame(columns=columns)

    summary_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for source_df in [summary_mode_df, overview_df]:
        if source_df.empty:
            continue
        for row in source_df.to_dict(orient="records"):
            key = (row["task_id"], str(row["feature_mode"]).lower())
            summary_lookup[key] = {**summary_lookup.get(key, {}), **row}

    rows: list[dict[str, Any]] = []
    if not master_df.empty:
        grouped = master_df.groupby(["task_id", "feature_mode"], sort=True)
        for (task_id, feature_mode), group_df in grouped:
            ordered = group_df.sort_values(["prefix_seconds", "test_macro_f1"], ascending=[True, False]).copy()
            best_row = ordered.sort_values(
                ["test_macro_f1", "prefix_seconds"],
                ascending=[False, True],
            ).iloc[0]
            full_row = ordered[ordered["prefix_seconds"] == 5.0]
            if full_row.empty:
                full_row = ordered.iloc[[-1]]
            full_row = full_row.iloc[0]

            earliest_twice = np.nan
            twice_candidates = ordered.loc[
                ordered["accuracy_exceeds_twice_random"], "prefix_seconds"
            ]
            if not twice_candidates.empty:
                earliest_twice = float(twice_candidates.min())

            earliest_90 = np.nan
            full_f1 = safe_float(full_row["test_macro_f1"])
            if not np.isnan(full_f1):
                threshold = 0.90 * full_f1
                candidates = ordered.loc[ordered["test_macro_f1"] >= threshold, "prefix_seconds"]
                if not candidates.empty:
                    earliest_90 = float(candidates.min())

            lookup = summary_lookup.get((task_id, feature_mode), {})
            rows.append(
                {
                    "task_name": task_id,
                    "task_id": task_id,
                    "task_label": task_label(task_id),
                    "task_group": task_group(task_id),
                    "feature_mode": feature_mode,
                    "chosen_model_name": first_non_empty(
                        lookup.get("chosen_model_name"),
                        best_row.get("chosen_model_name"),
                    ),
                    "number_of_classes": first_non_empty(
                        safe_int(lookup.get("number_of_classes")),
                        safe_int(best_row.get("number_of_classes")),
                    ),
                    "number_of_files_used": first_non_empty(
                        safe_int(lookup.get("number_of_files_used")),
                        safe_int(best_row.get("number_of_files_used")),
                    ),
                    "number_of_windows_used": first_non_empty(
                        safe_int(lookup.get("number_of_windows_used")),
                        safe_int(best_row.get("number_of_windows_used")),
                    ),
                    "best_prefix_by_test_macro_f1": first_non_empty(
                        safe_float(lookup.get("best_prefix_by_test_macro_f1")),
                        safe_float(best_row.get("prefix_seconds")),
                    ),
                    "best_prefix_test_macro_f1": first_non_empty(
                        safe_float(lookup.get("best_prefix_test_macro_f1")),
                        safe_float(best_row.get("test_macro_f1")),
                    ),
                    "full_window_5s_test_macro_f1": first_non_empty(
                        safe_float(lookup.get("full_window_5s_test_macro_f1")),
                        safe_float(full_row.get("test_macro_f1")),
                    ),
                    "earliest_prefix_90pct_of_full": first_non_empty(
                        safe_float(lookup.get("earliest_prefix_90pct_of_full")),
                        earliest_90,
                    ),
                    "earliest_prefix_above_twice_random_accuracy": first_non_empty(
                        safe_float(lookup.get("earliest_prefix_above_twice_random_accuracy")),
                        earliest_twice,
                    ),
                    "status": worst_status(
                        [
                            lookup.get("status"),
                            best_row.get("status"),
                            full_row.get("status"),
                        ]
                    ),
                }
            )

    summary_df = pd.DataFrame(rows, columns=columns)

    if not overview_df.empty:
        existing_keys = {
            (row["task_id"], row["feature_mode"])
            for row in summary_df.to_dict(orient="records")
        }
        extra_rows = []
        for row in overview_df.to_dict(orient="records"):
            key = (row["task_id"], row["feature_mode"])
            if key not in existing_keys:
                extra_rows.append({column: row.get(column) for column in columns})
        if extra_rows:
            summary_df = pd.concat([summary_df, pd.DataFrame(extra_rows)], ignore_index=True, sort=False)

    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            ["task_name", "feature_mode"],
            key=lambda series: series.map(TASK_ORDER_INDEX) if series.name == "task_name" else series,
        ).reset_index(drop=True)

    return summary_df


def build_feature_mode_comparison(master_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "task_name",
        "task_label",
        "task_group",
        "prefix_seconds",
        "full7_test_macro_f1",
        "attacker4_test_macro_f1",
        "macro_f1_gap_full7_minus_attacker4",
        "full7_test_accuracy",
        "attacker4_test_accuracy",
        "accuracy_gap_full7_minus_attacker4",
    ]
    if master_df.empty:
        return pd.DataFrame(columns=columns)

    metric_df = master_df[
        [
            "task_id",
            "prefix_seconds",
            "feature_mode",
            "test_accuracy",
            "test_macro_f1",
        ]
    ].copy()
    pivot = metric_df.pivot_table(
        index=["task_id", "prefix_seconds"],
        columns="feature_mode",
        values=["test_accuracy", "test_macro_f1"],
        aggfunc="first",
    )
    pivot.columns = [f"{mode}_{metric}" for metric, mode in pivot.columns]
    pivot = pivot.reset_index()
    for required in [
        "full7_test_macro_f1",
        "attacker4_test_macro_f1",
        "full7_test_accuracy",
        "attacker4_test_accuracy",
    ]:
        if required not in pivot.columns:
            pivot[required] = np.nan
    pivot["task_name"] = pivot["task_id"]
    pivot["task_label"] = pivot["task_id"].map(task_label)
    pivot["task_group"] = pivot["task_id"].map(task_group)
    pivot["macro_f1_gap_full7_minus_attacker4"] = (
        pivot["full7_test_macro_f1"] - pivot["attacker4_test_macro_f1"]
    )
    pivot["accuracy_gap_full7_minus_attacker4"] = (
        pivot["full7_test_accuracy"] - pivot["attacker4_test_accuracy"]
    )
    return pivot[columns].sort_values(
        ["task_name", "prefix_seconds"],
        key=lambda series: series.map(TASK_ORDER_INDEX) if series.name == "task_name" else series,
    )


def load_live_prefix_stage(logger: logging.Logger) -> dict[str, Any]:
    master_df, master_path = read_first_csv(
        [LIVE_PREFIX_ROOT / "shared" / "live_prefix_master_metrics.csv"],
        logger,
    )
    overview_df, overview_path = read_first_csv(
        [LIVE_PREFIX_ROOT / "shared" / "live_prefix_task_overview.csv"],
        logger,
    )
    comparison_df, comparison_path = read_first_csv(
        [LIVE_PREFIX_ROOT / "shared" / "feature_mode_comparison.csv"],
        logger,
    )
    summary_json, summary_path = read_first_json(
        [LIVE_PREFIX_ROOT / "shared" / "live_prefix_task_summary.json"],
        logger,
    )

    if master_path:
        logger.info("Live-prefix master source: %s", master_path)
    if overview_path:
        logger.info("Live-prefix overview source: %s", overview_path)
    if comparison_path:
        logger.info("Live-prefix feature-mode comparison source: %s", comparison_path)
    if summary_path:
        logger.info("Live-prefix summary source: %s", summary_path)

    if master_df.empty:
        logger.warning("Shared live-prefix master metrics missing or empty; scanning task folders.")
        master_df = scan_live_prefix_task_folders(LIVE_PREFIX_ROOT, logger)

    master_df = clean_live_master(master_df, logger)

    logical_tasks_df, mode_summaries_df = build_live_aux_tables(summary_json)
    overview_df = clean_live_mode_summary(overview_df)
    mode_summaries_df = clean_live_mode_summary(mode_summaries_df)

    computed_overview_df = summarize_live_modes(master_df, mode_summaries_df, overview_df)
    computed_comparison_df = build_feature_mode_comparison(master_df)

    if comparison_df.empty:
        comparison_df = computed_comparison_df.copy()
    else:
        comparison_df = coerce_numeric_columns(
            comparison_df.copy(),
            [
                "prefix_seconds",
                "full7_test_accuracy",
                "full7_test_macro_f1",
                "attacker4_test_accuracy",
                "attacker4_test_macro_f1",
                "accuracy_gap_full7_minus_attacker4",
                "macro_f1_gap_full7_minus_attacker4",
            ],
        )
        comparison_df["task_id"] = comparison_df.apply(
            lambda row: canonical_task_id(task_name=row.get("task_name")), axis=1
        )
        comparison_df = comparison_df[comparison_df["task_id"].notna()].copy()
        comparison_df["task_name"] = comparison_df["task_id"]
        comparison_df["task_label"] = comparison_df["task_id"].map(task_label)
        comparison_df["task_group"] = comparison_df["task_id"].map(task_group)
        comparison_df = comparison_df[
            [
                "task_name",
                "task_label",
                "task_group",
                "prefix_seconds",
                "full7_test_macro_f1",
                "attacker4_test_macro_f1",
                "macro_f1_gap_full7_minus_attacker4",
                "full7_test_accuracy",
                "attacker4_test_accuracy",
                "accuracy_gap_full7_minus_attacker4",
            ]
        ]
        comparison_df = comparison_df.sort_values(
            ["task_name", "prefix_seconds"],
            key=lambda series: series.map(TASK_ORDER_INDEX) if series.name == "task_name" else series,
        )

    logger.info("Live-prefix logical tasks loaded: %d", len(logical_tasks_df))
    logger.info("Live-prefix mode summaries loaded: %d", len(computed_overview_df))
    return {
        "master_metrics": master_df,
        "task_overview": computed_overview_df,
        "comparison": comparison_df,
        "logical_tasks": logical_tasks_df,
    }


def get_mode_rows(master_df: pd.DataFrame, task_id: str, feature_mode: str) -> pd.DataFrame:
    if master_df.empty:
        return pd.DataFrame()
    return master_df[
        (master_df["task_id"] == task_id) & (master_df["feature_mode"] == feature_mode)
    ].sort_values("prefix_seconds")


def get_prefix_metric(rows: pd.DataFrame, prefix_seconds: float, column: str) -> float:
    if rows.empty or column not in rows.columns:
        return np.nan
    subset = rows[np.isclose(rows["prefix_seconds"], prefix_seconds)]
    if subset.empty:
        return np.nan
    return safe_float(subset.iloc[0][column])


def get_best_prefix_row(rows: pd.DataFrame) -> pd.Series | None:
    if rows.empty:
        return None
    ordered = rows.sort_values(
        ["test_macro_f1", "prefix_seconds"],
        ascending=[False, True],
    )
    return ordered.iloc[0]


def find_mode_summary_row(task_overview: pd.DataFrame, task_id: str, feature_mode: str) -> pd.Series | None:
    if task_overview.empty:
        return None
    subset = task_overview[
        (task_overview["task_name"] == task_id) & (task_overview["feature_mode"] == feature_mode)
    ]
    if subset.empty:
        return None
    return subset.iloc[0]


def build_final_task_comparison(
    baseline_records: dict[str, dict[str, Any]],
    dl_records: dict[str, dict[str, Any]],
    live_data: dict[str, Any],
) -> pd.DataFrame:
    columns = [
        "task_name",
        "task_group",
        "baseline_best_model",
        "baseline_best_test_macro_f1",
        "dl_core_best_model",
        "dl_core_best_test_macro_f1",
        "better_stage_between_baseline_and_dl",
        "best_full7_prefix",
        "best_full7_prefix_test_macro_f1",
        "best_attacker4_prefix",
        "best_attacker4_prefix_test_macro_f1",
        "attacker4_5s_test_macro_f1",
        "attacker4_1s_test_macro_f1",
        "full7_5s_test_macro_f1",
        "full7_1s_test_macro_f1",
        "attacker4_vs_full7_gap_at_1s",
        "attacker4_vs_full7_gap_at_5s",
        "status",
    ]

    master_df = live_data["master_metrics"]
    task_overview = live_data["task_overview"]
    rows: list[dict[str, Any]] = []

    for task_id in TASK_ORDER:
        baseline = baseline_records.get(task_id, {})
        dl = dl_records.get(task_id, {})
        full7_rows = get_mode_rows(master_df, task_id, "full7")
        attacker4_rows = get_mode_rows(master_df, task_id, "attacker4")
        full7_best = get_best_prefix_row(full7_rows)
        attacker4_best = get_best_prefix_row(attacker4_rows)
        full7_summary = find_mode_summary_row(task_overview, task_id, "full7")
        attacker4_summary = find_mode_summary_row(task_overview, task_id, "attacker4")

        statuses = [
            baseline.get("status"),
            dl.get("status"),
            full7_summary.get("status") if full7_summary is not None else None,
            attacker4_summary.get("status") if attacker4_summary is not None else None,
        ]

        baseline_f1 = safe_float(baseline.get("best_test_macro_f1"))
        dl_f1 = safe_float(dl.get("best_test_macro_f1"))
        full7_1s = get_prefix_metric(full7_rows, 1.0, "test_macro_f1")
        full7_5s = get_prefix_metric(full7_rows, 5.0, "test_macro_f1")
        attacker4_1s = get_prefix_metric(attacker4_rows, 1.0, "test_macro_f1")
        attacker4_5s = get_prefix_metric(attacker4_rows, 5.0, "test_macro_f1")

        rows.append(
            {
                "task_name": task_id,
                "task_group": task_group(task_id),
                "baseline_best_model": baseline.get("best_model_name"),
                "baseline_best_test_macro_f1": baseline_f1,
                "dl_core_best_model": dl.get("best_model_name"),
                "dl_core_best_test_macro_f1": dl_f1,
                "better_stage_between_baseline_and_dl": compare_stages(baseline_f1, dl_f1),
                "best_full7_prefix": safe_float(
                    first_non_empty(
                        full7_summary.get("best_prefix_by_test_macro_f1") if full7_summary is not None else None,
                        full7_best.get("prefix_seconds") if full7_best is not None else None,
                    )
                ),
                "best_full7_prefix_test_macro_f1": safe_float(
                    first_non_empty(
                        full7_summary.get("best_prefix_test_macro_f1") if full7_summary is not None else None,
                        full7_best.get("test_macro_f1") if full7_best is not None else None,
                    )
                ),
                "best_attacker4_prefix": safe_float(
                    first_non_empty(
                        attacker4_summary.get("best_prefix_by_test_macro_f1")
                        if attacker4_summary is not None
                        else None,
                        attacker4_best.get("prefix_seconds") if attacker4_best is not None else None,
                    )
                ),
                "best_attacker4_prefix_test_macro_f1": safe_float(
                    first_non_empty(
                        attacker4_summary.get("best_prefix_test_macro_f1")
                        if attacker4_summary is not None
                        else None,
                        attacker4_best.get("test_macro_f1") if attacker4_best is not None else None,
                    )
                ),
                "attacker4_5s_test_macro_f1": attacker4_5s,
                "attacker4_1s_test_macro_f1": attacker4_1s,
                "full7_5s_test_macro_f1": full7_5s,
                "full7_1s_test_macro_f1": full7_1s,
                "attacker4_vs_full7_gap_at_1s": attacker4_1s - full7_1s,
                "attacker4_vs_full7_gap_at_5s": attacker4_5s - full7_5s,
                "status": worst_status(statuses),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def build_main_tasks_summary(final_task_comparison: pd.DataFrame) -> pd.DataFrame:
    rename_columns = {
        "task_name": "task",
        "baseline_best_model": "baseline_model",
        "baseline_best_test_macro_f1": "baseline_macro_f1",
        "dl_core_best_model": "dl_core_model",
        "dl_core_best_test_macro_f1": "dl_core_macro_f1",
        "better_stage_between_baseline_and_dl": "better_stage",
        "best_full7_prefix": "full7_best_prefix_s",
        "best_full7_prefix_test_macro_f1": "full7_best_macro_f1",
        "best_attacker4_prefix": "attacker4_best_prefix_s",
        "best_attacker4_prefix_test_macro_f1": "attacker4_best_macro_f1",
        "attacker4_1s_test_macro_f1": "attacker4_1s_macro_f1",
        "attacker4_5s_test_macro_f1": "attacker4_5s_macro_f1",
    }
    columns = [
        "task",
        "baseline_model",
        "baseline_macro_f1",
        "dl_core_model",
        "dl_core_macro_f1",
        "better_stage",
        "full7_best_prefix_s",
        "full7_best_macro_f1",
        "attacker4_best_prefix_s",
        "attacker4_best_macro_f1",
        "attacker4_1s_macro_f1",
        "attacker4_5s_macro_f1",
        "status",
    ]
    filtered = final_task_comparison[
        final_task_comparison["task_name"].isin(MAIN_TASKS)
    ].copy()
    filtered = filtered.rename(columns=rename_columns)
    return filtered[columns]


def build_live_prefix_selected_tasks(master_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "task_name",
        "feature_mode",
        "prefix_seconds",
        "chosen_model_name",
        "test_accuracy",
        "test_macro_f1",
        "weighted_f1",
        "random_chance_baseline",
        "twice_random_threshold",
        "accuracy_exceeds_twice_random",
        "task_group",
    ]
    if master_df.empty:
        return pd.DataFrame(columns=columns)

    filtered = master_df[master_df["task_id"].isin(TASK_ORDER)].copy()
    filtered["task_name"] = filtered["task_id"]
    filtered["task_group"] = filtered["task_id"].map(task_group)
    return filtered[columns].sort_values(
        ["task_name", "feature_mode", "prefix_seconds"],
        key=lambda series: series.map(TASK_ORDER_INDEX) if series.name == "task_name" else series,
    )


def suitable_for_privacy_claim(task_id: str, earliest_twice: float, earliest_90: float) -> str:
    if task_group(task_id) == "exploratory":
        return "no"
    if np.isnan(earliest_twice) or np.isnan(earliest_90):
        return "no"
    return "yes" if earliest_twice <= 3.0 and earliest_90 <= 3.0 else "no"


def build_privacy_claim_support_table(master_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "task_name",
        "feature_mode",
        "number_of_classes",
        "full_window_5s_test_macro_f1",
        "earliest_prefix_above_twice_random_accuracy",
        "earliest_prefix_90pct_of_full",
        "strongest_short_prefix_under_3s",
        "suitable_for_core_privacy_claim",
        "notes",
    ]
    if master_df.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for task_id in TASK_ORDER:
        for feature_mode in ["attacker4", "full7"]:
            mode_rows = get_mode_rows(master_df, task_id, feature_mode)
            if mode_rows.empty:
                rows.append(
                    {
                        "task_name": task_id,
                        "feature_mode": feature_mode,
                        "number_of_classes": np.nan,
                        "full_window_5s_test_macro_f1": np.nan,
                        "earliest_prefix_above_twice_random_accuracy": np.nan,
                        "earliest_prefix_90pct_of_full": np.nan,
                        "strongest_short_prefix_under_3s": np.nan,
                        "suitable_for_core_privacy_claim": "no",
                        "notes": "No live-prefix results were available for this task/mode.",
                    }
                )
                continue

            full_5s = get_prefix_metric(mode_rows, 5.0, "test_macro_f1")
            if np.isnan(full_5s):
                full_5s = safe_float(mode_rows.iloc[-1]["test_macro_f1"])

            earliest_twice = np.nan
            twice_candidates = mode_rows.loc[
                mode_rows["accuracy_exceeds_twice_random"], "prefix_seconds"
            ]
            if not twice_candidates.empty:
                earliest_twice = float(twice_candidates.min())

            earliest_90 = np.nan
            if not np.isnan(full_5s):
                ninety_candidates = mode_rows.loc[
                    mode_rows["test_macro_f1"] >= 0.90 * full_5s, "prefix_seconds"
                ]
                if not ninety_candidates.empty:
                    earliest_90 = float(ninety_candidates.min())

            short_best = safe_float(
                mode_rows.loc[mode_rows["prefix_seconds"] <= 3.0, "test_macro_f1"].max()
            )
            suitability = suitable_for_privacy_claim(task_id, earliest_twice, earliest_90)

            note_parts = []
            if np.isnan(earliest_twice):
                note_parts.append("Accuracy never cleared the twice-random threshold in available prefixes.")
            else:
                note_parts.append(f"Accuracy cleared twice-random by {fmt_prefix(earliest_twice)}.")
            if np.isnan(earliest_90):
                note_parts.append("The task did not reach 90% of its 5s macro F1 in the available short prefixes.")
            else:
                note_parts.append(f"Reached 90% of 5s macro F1 by {fmt_prefix(earliest_90)}.")
            if task_group(task_id) == "exploratory":
                note_parts.append("Exploratory task; interpret cautiously in the thesis narrative.")
            elif feature_mode == "attacker4":
                note_parts.append("Attacker4 is the cleaner privacy-adversary setting.")
            else:
                note_parts.append("Full7 is the richer monitoring-system setting.")

            rows.append(
                {
                    "task_name": task_id,
                    "feature_mode": feature_mode,
                    "number_of_classes": safe_int(mode_rows["number_of_classes"].dropna().iloc[0])
                    if mode_rows["number_of_classes"].notna().any()
                    else np.nan,
                    "full_window_5s_test_macro_f1": full_5s,
                    "earliest_prefix_above_twice_random_accuracy": earliest_twice,
                    "earliest_prefix_90pct_of_full": earliest_90,
                    "strongest_short_prefix_under_3s": short_best,
                    "suitable_for_core_privacy_claim": suitability,
                    "notes": " ".join(note_parts),
                }
            )

    return pd.DataFrame(rows, columns=columns)


def build_attacker4_main_tasks_table(master_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "task_name",
        "1s_test_macro_f1",
        "2s_test_macro_f1",
        "3s_test_macro_f1",
        "5s_test_macro_f1",
        "earliest_prefix_above_twice_random_accuracy",
        "earliest_prefix_90pct_of_full",
        "chosen_model_name",
    ]
    if master_df.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for task_id in MAIN_TASKS:
        mode_rows = get_mode_rows(master_df, task_id, "attacker4")
        if mode_rows.empty:
            rows.append(
                {
                    "task_name": task_id,
                    "1s_test_macro_f1": np.nan,
                    "2s_test_macro_f1": np.nan,
                    "3s_test_macro_f1": np.nan,
                    "5s_test_macro_f1": np.nan,
                    "earliest_prefix_above_twice_random_accuracy": np.nan,
                    "earliest_prefix_90pct_of_full": np.nan,
                    "chosen_model_name": np.nan,
                }
            )
            continue

        full_5s = get_prefix_metric(mode_rows, 5.0, "test_macro_f1")
        earliest_twice = np.nan
        twice_candidates = mode_rows.loc[
            mode_rows["accuracy_exceeds_twice_random"], "prefix_seconds"
        ]
        if not twice_candidates.empty:
            earliest_twice = float(twice_candidates.min())

        earliest_90 = np.nan
        if not np.isnan(full_5s):
            ninety_candidates = mode_rows.loc[
                mode_rows["test_macro_f1"] >= 0.90 * full_5s, "prefix_seconds"
            ]
            if not ninety_candidates.empty:
                earliest_90 = float(ninety_candidates.min())

        rows.append(
            {
                "task_name": task_id,
                "1s_test_macro_f1": get_prefix_metric(mode_rows, 1.0, "test_macro_f1"),
                "2s_test_macro_f1": get_prefix_metric(mode_rows, 2.0, "test_macro_f1"),
                "3s_test_macro_f1": get_prefix_metric(mode_rows, 3.0, "test_macro_f1"),
                "5s_test_macro_f1": full_5s,
                "earliest_prefix_above_twice_random_accuracy": earliest_twice,
                "earliest_prefix_90pct_of_full": earliest_90,
                "chosen_model_name": first_non_empty(
                    mode_rows["chosen_model_name"].dropna().iloc[0]
                    if mode_rows["chosen_model_name"].notna().any()
                    else None
                ),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def build_full7_vs_attacker4_summary(comparison_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "task_name",
        "prefix_seconds",
        "full7_test_macro_f1",
        "attacker4_test_macro_f1",
        "macro_f1_gap_full7_minus_attacker4",
        "full7_test_accuracy",
        "attacker4_test_accuracy",
        "accuracy_gap_full7_minus_attacker4",
    ]
    if comparison_df.empty:
        return pd.DataFrame(columns=columns)
    return comparison_df[columns].copy()


def create_baseline_vs_dl_figure(final_df: pd.DataFrame, logger: logging.Logger) -> None:
    df = final_df[
        final_df["task_name"].isin([task for task in TASK_ORDER if task != "video_vs_baseline"])
    ].copy()
    if df.empty:
        logger.warning("Skipping baseline_vs_dl_by_task.png because no data was available.")
        return

    x = np.arange(len(df))
    width = 0.38
    labels = [wrap_label(task_label(task_id)) for task_id in df["task_name"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        x - width / 2,
        df["baseline_best_test_macro_f1"],
        width=width,
        label="Baseline ML",
        color=PLOT_COLORS["baseline"],
    )
    ax.bar(
        x + width / 2,
        df["dl_core_best_test_macro_f1"],
        width=width,
        label="DL Core",
        color=PLOT_COLORS["dl_core"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Baseline ML vs DL Core by Task")
    ax.legend()
    save_figure(fig, OUTPUT_DIRS["figures"] / "baseline_vs_dl_by_task.png", logger)


def create_live_mode_bar_figure(
    comparison_df: pd.DataFrame,
    prefix_seconds: float,
    filename: str,
    title: str,
    logger: logging.Logger,
) -> None:
    subset = comparison_df[np.isclose(comparison_df["prefix_seconds"], prefix_seconds)].copy()
    if subset.empty:
        logger.warning("Skipping %s because prefix %.1fs data was not available.", filename, prefix_seconds)
        return

    subset = subset.sort_values("task_name", key=lambda series: series.map(TASK_ORDER_INDEX))
    x = np.arange(len(subset))
    width = 0.38
    labels = [wrap_label(task_label(task_id)) for task_id in subset["task_name"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        x - width / 2,
        subset["attacker4_test_macro_f1"],
        width=width,
        label="attacker4",
        color=PLOT_COLORS["attacker4"],
    )
    ax.bar(
        x + width / 2,
        subset["full7_test_macro_f1"],
        width=width,
        label="full7",
        color=PLOT_COLORS["full7"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Macro F1")
    ax.set_title(title)
    ax.legend()
    save_figure(fig, OUTPUT_DIRS["figures"] / filename, logger)


def create_prefix_curve_figure(
    master_df: pd.DataFrame,
    feature_mode: str,
    task_ids: list[str],
    filename: str,
    title: str,
    logger: logging.Logger,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    plotted = False
    for task_id in task_ids:
        mode_rows = get_mode_rows(master_df, task_id, feature_mode)
        if mode_rows.empty:
            continue
        ax.plot(
            mode_rows["prefix_seconds"],
            mode_rows["test_macro_f1"],
            marker="o",
            linewidth=2,
            label=task_label(task_id),
        )
        plotted = True

    if not plotted:
        logger.warning("Skipping %s because no prefix-curve data was available.", filename)
        plt.close(fig)
        return

    ax.set_xticks(sorted(master_df["prefix_seconds"].dropna().unique()))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Prefix Length (seconds)")
    ax.set_ylabel("Test Macro F1")
    ax.set_title(title)
    ax.legend(loc="best")
    save_figure(fig, OUTPUT_DIRS["figures"] / filename, logger)


def create_prefix_comparison_figure(master_df: pd.DataFrame, logger: logging.Logger) -> None:
    if master_df.empty:
        logger.warning("Skipping main_tasks_prefix_curves_comparison.png because no live-prefix data was available.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    for axis in axes:
        axis.set_visible(False)

    for idx, task_id in enumerate(MAIN_TASKS):
        axis = axes[idx]
        axis.set_visible(True)
        attacker_rows = get_mode_rows(master_df, task_id, "attacker4")
        full_rows = get_mode_rows(master_df, task_id, "full7")
        if not attacker_rows.empty:
            axis.plot(
                attacker_rows["prefix_seconds"],
                attacker_rows["test_macro_f1"],
                marker="o",
                linewidth=2,
                color=PLOT_COLORS["attacker4"],
                label="attacker4",
            )
        if not full_rows.empty:
            axis.plot(
                full_rows["prefix_seconds"],
                full_rows["test_macro_f1"],
                marker="o",
                linewidth=2,
                color=PLOT_COLORS["full7"],
                label="full7",
            )
        axis.set_title(task_label(task_id))
        axis.set_ylim(0, 1.05)
        axis.set_xlabel("Prefix (s)")
        axis.set_ylabel("Test Macro F1")
        axis.legend(loc="lower right")

    fig.suptitle("Main Tasks: attacker4 vs full7 Across Prefixes", y=1.02)
    save_figure(fig, OUTPUT_DIRS["figures"] / "main_tasks_prefix_curves_comparison.png", logger)


def create_attacker4_1s_vs_5s_figure(attacker4_main_df: pd.DataFrame, logger: logging.Logger) -> None:
    if attacker4_main_df.empty:
        logger.warning("Skipping attacker4_main_tasks_1s_vs_5s.png because no attacker4 data was available.")
        return

    x = np.arange(len(attacker4_main_df))
    width = 0.38
    labels = [wrap_label(task_label(task_id)) for task_id in attacker4_main_df["task_name"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        x - width / 2,
        attacker4_main_df["1s_test_macro_f1"],
        width=width,
        label="1s",
        color="#8c564b",
    )
    ax.bar(
        x + width / 2,
        attacker4_main_df["5s_test_macro_f1"],
        width=width,
        label="5s",
        color=PLOT_COLORS["attacker4"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Macro F1")
    ax.set_title("attacker4 Main Tasks: 1s vs 5s")
    ax.legend()
    save_figure(fig, OUTPUT_DIRS["figures"] / "attacker4_main_tasks_1s_vs_5s.png", logger)


def create_final_stage_best_per_task_figure(final_df: pd.DataFrame, logger: logging.Logger) -> None:
    if final_df.empty:
        logger.warning("Skipping final_stage_best_per_task.png because no summary data was available.")
        return

    x = np.arange(len(final_df))
    width = 0.2
    labels = [wrap_label(task_label(task_id)) for task_id in final_df["task_name"]]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(
        x - 1.5 * width,
        final_df["baseline_best_test_macro_f1"],
        width=width,
        label="Baseline ML",
        color=PLOT_COLORS["baseline"],
    )
    ax.bar(
        x - 0.5 * width,
        final_df["dl_core_best_test_macro_f1"],
        width=width,
        label="DL Core",
        color=PLOT_COLORS["dl_core"],
    )
    ax.bar(
        x + 0.5 * width,
        final_df["best_full7_prefix_test_macro_f1"],
        width=width,
        label="Live Prefix full7",
        color=PLOT_COLORS["full7"],
    )
    ax.bar(
        x + 1.5 * width,
        final_df["best_attacker4_prefix_test_macro_f1"],
        width=width,
        label="Live Prefix attacker4",
        color=PLOT_COLORS["attacker4"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Best Test Macro F1")
    ax.set_title("Best Performance by Final Evaluation Stage")
    ax.legend(loc="upper center", ncol=4)
    save_figure(fig, OUTPUT_DIRS["figures"] / "final_stage_best_per_task.png", logger)


def create_privacy_heatmap(master_df: pd.DataFrame, logger: logging.Logger) -> None:
    prefixes = [1.0, 2.0, 3.0, 5.0]
    matrix = np.full((len(MAIN_TASKS), len(prefixes)), np.nan)
    for row_idx, task_id in enumerate(MAIN_TASKS):
        mode_rows = get_mode_rows(master_df, task_id, "attacker4")
        for col_idx, prefix in enumerate(prefixes):
            matrix[row_idx, col_idx] = get_prefix_metric(mode_rows, prefix, "test_macro_f1")

    if np.isnan(matrix).all():
        logger.warning("Skipping privacy_claim_support_heatmap.png because attacker4 heatmap data was unavailable.")
        return

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#efefef")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(prefixes)))
    ax.set_xticklabels([f"{int(prefix)}s" for prefix in prefixes])
    ax.set_yticks(np.arange(len(MAIN_TASKS)))
    ax.set_yticklabels([task_label(task_id) for task_id in MAIN_TASKS])
    ax.set_title("attacker4 Inferability Heatmap for Main Tasks")

    for row_idx in range(len(MAIN_TASKS)):
        for col_idx in range(len(prefixes)):
            value = matrix[row_idx, col_idx]
            text = "N/A" if np.isnan(value) else f"{value:.2f}"
            ax.text(col_idx, row_idx, text, ha="center", va="center", fontsize=9)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Test Macro F1")
    save_figure(fig, OUTPUT_DIRS["figures"] / "privacy_claim_support_heatmap.png", logger)


def create_figures(
    final_task_comparison: pd.DataFrame,
    comparison_df: pd.DataFrame,
    master_df: pd.DataFrame,
    attacker4_main_df: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    create_baseline_vs_dl_figure(final_task_comparison, logger)
    create_live_mode_bar_figure(
        comparison_df,
        prefix_seconds=1.0,
        filename="attacker4_vs_full7_at_1s.png",
        title="attacker4 vs full7 at 1 Second",
        logger=logger,
    )
    create_live_mode_bar_figure(
        comparison_df,
        prefix_seconds=5.0,
        filename="attacker4_vs_full7_at_5s.png",
        title="attacker4 vs full7 at 5 Seconds",
        logger=logger,
    )
    create_prefix_curve_figure(
        master_df,
        feature_mode="attacker4",
        task_ids=MAIN_TASKS,
        filename="main_tasks_prefix_curves_attacker4.png",
        title="Main Tasks: attacker4 Prefix Curves",
        logger=logger,
    )
    create_prefix_curve_figure(
        master_df,
        feature_mode="full7",
        task_ids=MAIN_TASKS,
        filename="main_tasks_prefix_curves_full7.png",
        title="Main Tasks: full7 Prefix Curves",
        logger=logger,
    )
    create_prefix_comparison_figure(master_df, logger)
    create_attacker4_1s_vs_5s_figure(attacker4_main_df, logger)
    create_final_stage_best_per_task_figure(final_task_comparison, logger)
    create_privacy_heatmap(master_df, logger)


def build_selected_task_summary_row(
    final_task_comparison: pd.DataFrame, task_id: str
) -> pd.DataFrame:
    row = final_task_comparison[final_task_comparison["task_name"] == task_id].copy()
    if row.empty:
        return pd.DataFrame()
    row.insert(1, "task_label", task_label(task_id))
    return row


def build_task_interpretation(
    task_id: str,
    final_task_comparison: pd.DataFrame,
    privacy_claim_df: pd.DataFrame,
    master_df: pd.DataFrame,
) -> str:
    final_row = final_task_comparison[final_task_comparison["task_name"] == task_id]
    if final_row.empty:
        return f"# {task_label(task_id)}\n\nNo consolidated data was available for this task.\n"
    final_row = final_row.iloc[0]

    baseline_f1 = safe_float(final_row["baseline_best_test_macro_f1"])
    dl_f1 = safe_float(final_row["dl_core_best_test_macro_f1"])
    attacker4_1s = safe_float(final_row["attacker4_1s_test_macro_f1"])
    attacker4_5s = safe_float(final_row["attacker4_5s_test_macro_f1"])
    full7_best = safe_float(final_row["best_full7_prefix_test_macro_f1"])
    attacker4_best = safe_float(final_row["best_attacker4_prefix_test_macro_f1"])

    privacy_row = privacy_claim_df[
        (privacy_claim_df["task_name"] == task_id)
        & (privacy_claim_df["feature_mode"] == "attacker4")
    ]
    privacy_row = privacy_row.iloc[0] if not privacy_row.empty else None

    narrative = [
        f"# {task_label(task_id)}",
        "",
        f"- Task group: `{task_group(task_id)}`",
        f"- Baseline best: `{first_non_empty(final_row['baseline_best_model'], 'N/A')}` with macro F1 {fmt_metric(baseline_f1)}",
        f"- DL core best: `{first_non_empty(final_row['dl_core_best_model'], 'N/A')}` with macro F1 {fmt_metric(dl_f1)}",
        f"- Better between baseline and DL: `{final_row['better_stage_between_baseline_and_dl']}`",
        f"- Best full7 prefix: {fmt_prefix(final_row['best_full7_prefix'])} with macro F1 {fmt_metric(full7_best)}",
        f"- Best attacker4 prefix: {fmt_prefix(final_row['best_attacker4_prefix'])} with macro F1 {fmt_metric(attacker4_best)}",
        f"- attacker4 short-prefix view: 1s = {fmt_metric(attacker4_1s)}, 5s = {fmt_metric(attacker4_5s)}",
        "",
        "## Interpretation",
    ]

    if not np.isnan(attacker4_5s):
        narrative.append(
            f"- Under attacker4, this task is {score_strength(attacker4_5s)} at 5s."
        )
    if not np.isnan(attacker4_1s):
        narrative.append(
            f"- At 1s, attacker4 remains {score_strength(attacker4_1s)}."
        )
    if privacy_row is not None:
        narrative.append(
            f"- Privacy-claim support: `{privacy_row['suitable_for_core_privacy_claim']}`. {privacy_row['notes']}"
        )
    if compare_stages(baseline_f1, dl_f1) == "baseline":
        narrative.append("- The tabular baseline remained stronger than the raw-sequence DL core for this task.")
    elif compare_stages(baseline_f1, dl_f1) == "dl_core":
        narrative.append("- The DL core improved over the baseline for this task.")
    elif compare_stages(baseline_f1, dl_f1) == "tie":
        narrative.append("- Baseline and DL core were effectively tied on this task.")
    else:
        narrative.append("- Baseline-vs-DL comparison was not fully available for this task.")

    if task_id in {"ffmpeg_task_type", "ffmpeg_decode_codec", "ffmpeg_resolution"}:
        narrative.append("- This is a tightly controlled FFmpeg attribute task, so strong inferability is especially relevant to the thesis privacy discussion.")
    elif task_id == "vlc_resolution":
        narrative.append("- This task reflects a more realistic playback setting and remains informative beyond the tightly controlled FFmpeg-only scenarios.")
    elif task_id == "workload":
        narrative.append("- This broader workload task is naturally harder because it mixes many application-level behaviors.")

    return "\n".join(narrative) + "\n"


def create_selected_task_exports(
    final_task_comparison: pd.DataFrame,
    privacy_claim_df: pd.DataFrame,
    master_df: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    prefix_columns = [
        "task_name",
        "feature_mode",
        "prefix_seconds",
        "chosen_model_name",
        "test_accuracy",
        "test_macro_f1",
        "weighted_f1",
        "random_chance_baseline",
        "twice_random_threshold",
        "accuracy_exceeds_twice_random",
        "task_group",
    ]

    for task_id in MAIN_TASKS:
        task_dir = OUTPUT_DIRS["selected_tasks"] / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        summary_df = build_selected_task_summary_row(final_task_comparison, task_id)
        save_dataframe(summary_df, task_dir / "task_summary.csv", logger)

        task_prefix_df = master_df[master_df["task_id"] == task_id].copy()
        if task_prefix_df.empty:
            task_prefix_export = pd.DataFrame(columns=prefix_columns)
        else:
            task_prefix_df["task_name"] = task_prefix_df["task_id"]
            task_prefix_df["task_group"] = task_prefix_df["task_id"].map(task_group)
            task_prefix_export = task_prefix_df[prefix_columns].sort_values(
                ["feature_mode", "prefix_seconds"]
            )
        save_dataframe(task_prefix_export, task_dir / "prefix_curve_data.csv", logger)

        interpretation = build_task_interpretation(
            task_id=task_id,
            final_task_comparison=final_task_comparison,
            privacy_claim_df=privacy_claim_df,
            master_df=master_df,
        )
        save_text(interpretation, task_dir / "task_interpretation.md", logger)


def top_task_for_metric(
    df: pd.DataFrame,
    column: str,
    task_ids: list[str],
) -> tuple[str | None, float]:
    subset = df[df["task_name"].isin(task_ids)].copy()
    subset = subset[subset[column].notna()].sort_values(
        column, ascending=False
    )
    if subset.empty:
        return None, np.nan
    best = subset.iloc[0]
    return str(best["task_name"]), safe_float(best[column])


def build_final_results_summary_markdown(
    final_task_comparison: pd.DataFrame,
    privacy_claim_df: pd.DataFrame,
) -> str:
    baseline_better = final_task_comparison[
        final_task_comparison["better_stage_between_baseline_and_dl"] == "baseline"
    ]["task_name"].tolist()
    dl_better = final_task_comparison[
        final_task_comparison["better_stage_between_baseline_and_dl"] == "dl_core"
    ]["task_name"].tolist()

    attacker4_privacy_yes = privacy_claim_df[
        (privacy_claim_df["feature_mode"] == "attacker4")
        & (privacy_claim_df["suitable_for_core_privacy_claim"] == "yes")
    ]["task_name"].tolist()

    strongest_attacker4 = final_task_comparison.sort_values(
        "best_attacker4_prefix_test_macro_f1", ascending=False
    )["task_name"].head(3).tolist()

    lines = [
        "# Final Results Summary",
        "",
        "## Completed Phases",
        "- Data collection, cleanup, audit, combination, final EDA, windowing, baseline ML, core DL, and live-prefix evaluation were completed before this consolidation script ran.",
        "- This pack freezes the post-experiment summaries without retraining any model.",
        "",
        "## Final Main Tasks",
    ]
    lines.extend([f"- {task_label(task_id)} (`{task_id}`)" for task_id in MAIN_TASKS])
    lines.extend(
        [
            "",
            "## Baseline vs DL Core",
            f"- Baseline was stronger on: {', '.join(baseline_better) if baseline_better else 'none'}",
            f"- DL core was stronger on: {', '.join(dl_better) if dl_better else 'none'}",
            "",
            "## Privacy Interpretation",
            f"- attacker4 remained strong enough for the core privacy claim on: {', '.join(attacker4_privacy_yes) if attacker4_privacy_yes else 'none'}",
            f"- The strongest tasks overall under attacker4 were: {', '.join(strongest_attacker4) if strongest_attacker4 else 'none'}",
            "",
            "## Task Scope",
            f"- Secondary tasks: {', '.join(SECONDARY_TASKS)}",
            f"- Exploratory tasks: {', '.join(EXPLORATORY_TASKS)}",
            "",
            "## Thesis-Ready Interpretation",
            "- Controlled FFmpeg attributes are the clearest and most stable signal family in the final pack.",
            "- VLC resolution remains meaningfully inferable outside the tightly controlled FFmpeg-only setting.",
            "- Workload is harder because it spans many behaviors, but it still retains non-trivial inferability under short attacker4 prefixes.",
            "- The attacker4 setting remains useful for privacy-risk discussion because several non-exploratory tasks remain inferable even under reduced channel access.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_core_findings_markdown(
    final_task_comparison: pd.DataFrame,
    live_comparison_df: pd.DataFrame,
) -> str:
    del live_comparison_df
    workload_row = final_task_comparison[final_task_comparison["task_name"] == "workload"]
    vlc_row = final_task_comparison[final_task_comparison["task_name"] == "vlc_resolution"]
    youtube_row = final_task_comparison[final_task_comparison["task_name"] == "youtube_resolution"]
    video_row = final_task_comparison[final_task_comparison["task_name"] == "video_vs_baseline"]

    workload_f1 = safe_float(workload_row["attacker4_5s_test_macro_f1"].iloc[0]) if not workload_row.empty else np.nan
    vlc_f1 = safe_float(vlc_row["attacker4_5s_test_macro_f1"].iloc[0]) if not vlc_row.empty else np.nan
    youtube_f1 = safe_float(youtube_row["best_attacker4_prefix_test_macro_f1"].iloc[0]) if not youtube_row.empty else np.nan
    video_f1 = safe_float(video_row["best_attacker4_prefix_test_macro_f1"].iloc[0]) if not video_row.empty else np.nan

    strong_ffmpeg = final_task_comparison[
        final_task_comparison["task_name"].isin(
            ["ffmpeg_task_type", "ffmpeg_decode_codec", "ffmpeg_resolution"]
        )
    ]
    strong_ffmpeg_list = ", ".join(strong_ffmpeg.sort_values(
        "best_attacker4_prefix_test_macro_f1", ascending=False
    )["task_name"].tolist())

    lines = [
        "# Core Findings",
        "",
        f"- Controlled FFmpeg attributes are highly inferable in the final pack, especially {strong_ffmpeg_list}.",
        f"- VLC resolution remains meaningfully inferable, with attacker4 5s macro F1 at {fmt_metric(vlc_f1)}.",
        f"- Workload is moderately inferable rather than trivial, with attacker4 5s macro F1 at {fmt_metric(workload_f1)}.",
        "- attacker4 often remains strong enough to support the privacy-risk discussion even after reducing the feature set from full7 to the four power channels.",
        f"- Binary video-vs-baseline is very easy in this dataset (best attacker4 macro F1 {fmt_metric(video_f1)}), but it should be treated as a coarse detector rather than a nuanced content classifier.",
        f"- YouTube resolution is exploratory only and should be interpreted cautiously because the data volume is limited, even though the best attacker4 macro F1 reached {fmt_metric(youtube_f1)}.",
    ]
    return "\n".join(lines) + "\n"


def build_limitations_markdown() -> str:
    lines = [
        "# Limitations and Scope",
        "",
        "- The final pack inherits the dataset composition and class balance of the completed experiments, so interpretation should stay aligned with those collection choices.",
        "- The binary video-vs-baseline task is easier in this dataset because the classes combine broad usage patterns rather than closely matched alternatives.",
        "- The YouTube-only resolution task should remain exploratory because it uses limited data and is therefore less stable than the main FFmpeg and VLC tasks.",
        "- attacker4 is the cleaner privacy model because it restricts the observer to the four RAPL power channels.",
        "- full7 is closer to a practical monitoring system because it includes the richer seven-channel view with CPU utilization, frequency, and temperature.",
        "- This pack is a consolidation layer only: it summarizes frozen outputs and does not retrain or re-tune any model.",
    ]
    return "\n".join(lines) + "\n"


def build_next_steps_markdown() -> str:
    lines = [
        "# Next Steps After Results",
        "",
        "- Use this frozen results pack as the primary source for thesis writing, tables, and final figure selection.",
        "- If desired after the thesis core is frozen, build a lightweight monitoring or demonstration app that reuses the chosen attacker4/full7 results instead of retraining models.",
        "- Treat channel ablation, robustness testing, domain transfer checks, and additional privacy stress tests as future work rather than core thesis requirements.",
        "- Keep the final narrative focused on what is already demonstrated: controlled FFmpeg attributes are strongly inferable, VLC resolution is meaningful, and short-prefix attacker4 results support the privacy discussion.",
    ]
    return "\n".join(lines) + "\n"


def create_reports(
    final_task_comparison: pd.DataFrame,
    privacy_claim_df: pd.DataFrame,
    live_comparison_df: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    save_text(
        build_final_results_summary_markdown(final_task_comparison, privacy_claim_df),
        OUTPUT_DIRS["reports"] / "final_results_summary.md",
        logger,
    )
    save_text(
        build_core_findings_markdown(final_task_comparison, live_comparison_df),
        OUTPUT_DIRS["reports"] / "core_findings.md",
        logger,
    )
    save_text(
        build_limitations_markdown(),
        OUTPUT_DIRS["reports"] / "limitations_and_scope.md",
        logger,
    )
    save_text(
        build_next_steps_markdown(),
        OUTPUT_DIRS["reports"] / "next_steps_after_results.md",
        logger,
    )


def console_summary(final_task_comparison: pd.DataFrame) -> str:
    attacker4_1s_task, attacker4_1s_value = top_task_for_metric(
        final_task_comparison,
        "attacker4_1s_test_macro_f1",
        MAIN_TASKS,
    )
    attacker4_5s_task, attacker4_5s_value = top_task_for_metric(
        final_task_comparison,
        "attacker4_5s_test_macro_f1",
        MAIN_TASKS,
    )

    baseline_count = int(
        (final_task_comparison["better_stage_between_baseline_and_dl"] == "baseline").sum()
    )
    dl_count = int(
        (final_task_comparison["better_stage_between_baseline_and_dl"] == "dl_core").sum()
    )
    if baseline_count > dl_count:
        stage_summary = f"baseline stronger on more tasks ({baseline_count} vs {dl_count})"
    elif dl_count > baseline_count:
        stage_summary = f"DL stronger on more tasks ({dl_count} vs {baseline_count})"
    else:
        stage_summary = f"baseline and DL tied ({baseline_count} each)"

    lines = [
        f"tasks_summarized: {len(final_task_comparison)}",
        f"main_tasks: {len(MAIN_TASKS)}",
        f"output_root: {OUTPUT_ROOT}",
        f"strongest_attacker4_main_task_at_1s: {attacker4_1s_task or 'N/A'} ({fmt_metric(attacker4_1s_value)})",
        f"strongest_attacker4_main_task_at_5s: {attacker4_5s_task or 'N/A'} ({fmt_metric(attacker4_5s_value)})",
        f"baseline_vs_dl_summary: {stage_summary}",
    ]
    return "\n".join(lines)


def main() -> None:
    ensure_output_dirs()
    logger = configure_logging()
    apply_plot_style()

    logger.info("Starting final thesis results pack build.")
    logger.info("BASELINE_ROOT=%s", BASELINE_ROOT)
    logger.info("DL_CORE_ROOT=%s", DL_CORE_ROOT)
    logger.info("LIVE_PREFIX_ROOT=%s", LIVE_PREFIX_ROOT)
    logger.info("OUTPUT_ROOT=%s", OUTPUT_ROOT)

    baseline_records = load_classic_stage(
        stage_name="baseline_suite",
        overview_paths=[BASELINE_ROOT / "shared" / "task_suite_overview.csv"],
        summary_paths=[
            BASELINE_ROOT / "shared" / "task_suite_summary.json",
            BASELINE_ROOT / "baseline_suite_summary.json",
        ],
        logger=logger,
    )
    dl_records = load_classic_stage(
        stage_name="dl_core",
        overview_paths=[DL_CORE_ROOT / "shared" / "dl_task_suite_overview.csv"],
        summary_paths=[
            DL_CORE_ROOT / "shared" / "dl_task_suite_summary.json",
            DL_CORE_ROOT / "dl_core_suite_summary.json",
        ],
        logger=logger,
    )
    live_data = load_live_prefix_stage(logger)

    final_task_comparison = build_final_task_comparison(
        baseline_records=baseline_records,
        dl_records=dl_records,
        live_data=live_data,
    )
    main_tasks_summary = build_main_tasks_summary(final_task_comparison)
    live_prefix_selected_tasks = build_live_prefix_selected_tasks(live_data["master_metrics"])
    privacy_claim_df = build_privacy_claim_support_table(live_data["master_metrics"])
    attacker4_main_df = build_attacker4_main_tasks_table(live_data["master_metrics"])
    full7_vs_attacker4_df = build_full7_vs_attacker4_summary(live_data["comparison"])

    save_dataframe(
        final_task_comparison,
        OUTPUT_DIRS["tables"] / "final_task_comparison.csv",
        logger,
    )
    save_dataframe(
        main_tasks_summary,
        OUTPUT_DIRS["tables"] / "main_tasks_summary.csv",
        logger,
    )
    save_dataframe(
        live_prefix_selected_tasks,
        OUTPUT_DIRS["tables"] / "live_prefix_selected_tasks.csv",
        logger,
    )
    save_dataframe(
        privacy_claim_df,
        OUTPUT_DIRS["tables"] / "privacy_claim_support_table.csv",
        logger,
    )
    save_dataframe(
        attacker4_main_df,
        OUTPUT_DIRS["tables"] / "attacker4_main_tasks_table.csv",
        logger,
    )
    save_dataframe(
        full7_vs_attacker4_df,
        OUTPUT_DIRS["tables"] / "full7_vs_attacker4_summary.csv",
        logger,
    )

    create_figures(
        final_task_comparison=final_task_comparison,
        comparison_df=live_data["comparison"],
        master_df=live_data["master_metrics"],
        attacker4_main_df=attacker4_main_df,
        logger=logger,
    )
    create_selected_task_exports(
        final_task_comparison=final_task_comparison,
        privacy_claim_df=privacy_claim_df,
        master_df=live_data["master_metrics"],
        logger=logger,
    )
    create_reports(
        final_task_comparison=final_task_comparison,
        privacy_claim_df=privacy_claim_df,
        live_comparison_df=live_data["comparison"],
        logger=logger,
    )

    logger.info("Final thesis results pack completed successfully.")
    print(console_summary(final_task_comparison))


if __name__ == "__main__":
    main()
