#!/usr/bin/env python3
"""Advanced FFmpeg batch collector for Intel RAPL traces.

This script complements collect_ffmpeg.py (manual/original flow) with
unattended batch workflows:
1) single_task
2) family_batch_one_source
3) family_batch_multi_source
"""

from __future__ import annotations

# VIDEORAPL_STATIC_HELP_GUARD
import sys
if any(argument in {'-h', '--help'} for argument in sys.argv[1:]):
    print('Collect controlled FFmpeg RAPL traces. Configure release/media roots with VIDEORAPL_DATA_ROOT and VIDEORAPL_MEDIA_ROOT; collection requires Linux RAPL access, FFmpeg, and the pinned environment.')
    raise SystemExit(0)

import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rapl_utils import (
    PowerSampler,
    RAPLReader,
    append_log_line,
    make_run_id,
    safe_mkdir,
    sanitize_filename_component,
    save_csv,
    save_json,
)


# =========================
# CONFIG (easy to edit)
# =========================
CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get("VIDEORAPL_DATA_ROOT", CODE_ROOT / ".." / "01_data")
).expanduser().resolve()
MEDIA_ROOT = Path(
    os.environ.get("VIDEORAPL_MEDIA_ROOT", DATA_ROOT / "source_media")
).expanduser().resolve()
VIDEO_DIR = MEDIA_ROOT
TRACE_DIR = DATA_ROOT / "raw" / "controlled_ffmpeg"
LOG_DIR = DATA_ROOT / "metadata" / "collection_logs" / "controlled_ffmpeg"

SAMPLING_INTERVAL_MS = 100
WARMUP_SECONDS = 10
COOLDOWN_SECONDS = 10
DEFAULT_DURATION_SECONDS = None  # None = full input
DEFAULT_STREAM_LOOP = 0
DEFAULT_NOTES = "ffmpeg batch run"
ENCODE_OUTPUT_EXT = "mkv"
WRITE_REAL_OUTPUT = False

MASTER_VIDEO_DIR = VIDEO_DIR / "masters"
ENCODED_VIDEO_DIR = VIDEO_DIR / "encoded"

# Keep this section easy to expand/edit.
SOURCE_VIDEOS: Dict[str, Dict[str, Any]] = {
    # 720p
    "xiph_big_buck_bunny_720p24": {
        "source_dataset": "xiph",
        "resolution": "720p",
        "master_path": str(MASTER_VIDEO_DIR / "720" / "xiph__big_buck_bunny_720p24.y4m"),
        "master_format": "y4m",
    },
    "xiph_ducks_take_off_720p50": {
        "source_dataset": "xiph",
        "resolution": "720p",
        "master_path": str(MASTER_VIDEO_DIR / "720" / "xiph_ducks_take_off_720p50.y4m"),
        "master_format": "y4m",
    },
    "xiph_fourpeople_720p60": {
        "source_dataset": "xiph",
        "resolution": "720p",
        "master_path": str(MASTER_VIDEO_DIR / "720" / "xiph__FourPeople_1280x720_60.y4m"),
        "master_format": "y4m",
    },
    "xiph_sintel_trailer_720p24": {
        "source_dataset": "xiph",
        "resolution": "720p",
        "master_path": str(MASTER_VIDEO_DIR / "720" / "xiph_sintel_trailer_2k_720p24.y4m"),
        "master_format": "y4m",
    },

    # 1080p
    "xiph_ducks_take_off_1080p50": {
        "source_dataset": "xiph",
        "resolution": "1080p",
        "master_path": str(MASTER_VIDEO_DIR / "1080" / "xiph_ducks_take_off_1080p50.y4m"),
        "master_format": "y4m",
    },
    "xiph_park_joy_1080p50": {
        "source_dataset": "xiph",
        "resolution": "1080p",
        "master_path": str(MASTER_VIDEO_DIR / "1080" / "xiph_park_joy_1080p50.y4m"),
        "master_format": "y4m",
    },
    "xiph_rush_field_cuts_1080p": {
        "source_dataset": "xiph",
        "resolution": "1080p",
        "master_path": str(MASTER_VIDEO_DIR / "1080" / "xiph_rush_field_cuts_1080p.y4m"),
        "master_format": "y4m",
    },
    "xiph_sintel_trailer_1080p24": {
        "source_dataset": "xiph",
        "resolution": "1080p",
        "master_path": str(MASTER_VIDEO_DIR / "1080" / "xiph_sintel_trailer_2k_1080p24.y4m"),
        "master_format": "y4m",
    },

    # 4K
    "uvg_beauty_4k": {
        "source_dataset": "uvg",
        "resolution": "4k",
        "master_path": str(MASTER_VIDEO_DIR / "4k" / "uvg_Beauty_3840x2160.yuv"),
        "master_format": "yuv",
        "raw_input": {
            "width": 3840,
            "height": 2160,
            "pix_fmt": "yuv420p",
            "fps": 120,
        },
    },
    "uvg_bosphorus_4k": {
        "source_dataset": "uvg",
        "resolution": "4k",
        "master_path": str(MASTER_VIDEO_DIR / "4k" / "uvg_Bosphorus_3840x2160.yuv"),
        "master_format": "yuv",
        "raw_input": {
            "width": 3840,
            "height": 2160,
            "pix_fmt": "yuv420p",
            "fps": 120,
        },
    },
    "uvg_honeybee_4k": {
        "source_dataset": "uvg",
        "resolution": "4k",
        "master_path": str(MASTER_VIDEO_DIR / "4k" / "uvg_HoneyBee_3840x2160.yuv"),
        "master_format": "yuv",
        "raw_input": {
            "width": 3840,
            "height": 2160,
            "pix_fmt": "yuv420p",
            "fps": 120,
        },
    },
}
DERIVED_CODEC_EXTENSIONS = {
    "h264": "mp4",
    "hevc": "mp4",
    "vp9": "webm",
    "av1": "mkv",
}

BATCH_MODES = (
    "single_task",
    "family_batch_one_source",
    "family_batch_multi_source",
)

TASK_FAMILIES = ("decode", "encode", "transcode")


@dataclass
class SourceBatchSettings:
    start_repetition_index: int = 1
    repetition_count: int = 1
    duration_override_s: Optional[float] = None
    stream_loop_value: int = 0
    cooldown_between_reps_s: float = 0.0
    cooldown_between_tasks_s: float = 0.0
    notes: str = DEFAULT_NOTES

    def repetition_range_text(self) -> str:
        end_idx = self.start_repetition_index + self.repetition_count - 1
        return f"{self.start_repetition_index}..{end_idx}"


def build_experiment_presets() -> Dict[str, List[dict]]:
    families: Dict[str, List[dict]] = {"decode": [], "encode": [], "transcode": []}

    for codec in ["h264", "hevc", "vp9", "av1"]:
        families["decode"].append(
            {
                "experiment_key": f"decode_{codec}",
                "task_type": "decode",
                "input_codec": codec,
                "output_codec": "",
            }
        )

    for codec in ["h264", "hevc", "vp9", "av1"]:
        families["encode"].append(
            {
                "experiment_key": f"encode_{codec}",
                "task_type": "encode",
                "input_codec": "master_source",
                "output_codec": codec,
            }
        )

    for codec in ["hevc", "vp9", "av1"]:
        families["transcode"].append(
            {
                "experiment_key": f"transcode_h264_to_{codec}",
                "task_type": "transcode",
                "input_codec": "h264",
                "output_codec": codec,
            }
        )

    return families


EXPERIMENT_FAMILIES = build_experiment_presets()


def _all_experiments() -> List[dict]:
    merged: List[dict] = []
    for family in TASK_FAMILIES:
        merged.extend(EXPERIMENT_FAMILIES[family])
    return merged


def codec_args(codec: str) -> List[str]:
    if codec == "h264":
        return ["-c:v", "libx264", "-preset", "medium", "-crf", "23"]
    if codec == "hevc":
        return ["-c:v", "libx265", "-preset", "medium", "-crf", "28"]
    if codec == "vp9":
        return ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "33"]
    if codec == "av1":
        return ["-c:v", "libaom-av1", "-b:v", "0", "-crf", "35", "-cpu-used", "4"]
    raise ValueError(f"Unsupported codec: {codec}")


def wait_seconds(seconds: float) -> None:
    if seconds <= 0:
        return
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(min(0.2, end - time.monotonic()))


def _ensure_readable_file(path_str: str) -> None:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path_str}")
    if not os.access(path, os.R_OK):
        raise OSError(f"Input file not readable: {path_str}")


def _stop_process(process: Optional[subprocess.Popen]) -> Optional[int]:
    if not process or process.poll() is not None:
        return process.returncode if process else None
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)
    return process.returncode


def _planned_output_mode(task_type: str) -> str:
    if task_type in {"encode", "transcode"} and WRITE_REAL_OUTPUT:
        return "file"
    return "null"


def _applied_stream_loop(task_type: str, stream_loop_value: int) -> int:
    if task_type in {"decode", "transcode"}:
        return stream_loop_value
    return 0


def _build_encoded_derivative_path(source_id: str, codec: str) -> str:
    ext = DERIVED_CODEC_EXTENSIONS.get(codec)
    if not ext:
        raise ValueError(f"Unsupported codec for encoded derivative path: {codec}")
    return str(ENCODED_VIDEO_DIR / source_id / f"{source_id}__{codec}.{ext}")


def _resolve_master_input(source_cfg: dict) -> Tuple[str, List[str]]:
    master_path = str(source_cfg.get("master_path", "")).strip()
    if not master_path:
        raise ValueError("SOURCE_VIDEOS entry is missing 'master_path'.")

    master_format = str(source_cfg.get("master_format", "")).strip().lower()
    pre_input_args: List[str] = []

    if master_format in {"", "y4m", "yuv4mpegpipe"}:
        return master_path, pre_input_args

    if master_format == "yuv":
        raw = source_cfg.get("raw_input", {})
        width = raw.get("width")
        height = raw.get("height")
        pix_fmt = raw.get("pix_fmt")
        fps = raw.get("fps")
        if width is None or height is None or not pix_fmt or fps is None:
            raise ValueError(
                "raw_input must include width/height/pix_fmt/fps for yuv master input."
            )
        pre_input_args.extend(
            [
                "-f",
                "rawvideo",
                "-pixel_format",
                str(pix_fmt),
                "-video_size",
                f"{int(width)}x{int(height)}",
                "-framerate",
                str(fps),
            ]
        )
        return master_path, pre_input_args

    pre_input_args.extend(["-f", master_format])
    return master_path, pre_input_args


def _resolve_experiment_input(source_id: str, source_cfg: dict, preset: dict) -> Tuple[str, List[str]]:
    task_type = preset["task_type"]

    if task_type == "encode":
        input_file, pre_input_args = _resolve_master_input(source_cfg)
        _ensure_readable_file(input_file)
        return input_file, pre_input_args

    if task_type == "decode":
        input_file = _build_encoded_derivative_path(source_id, preset["input_codec"])
        _ensure_readable_file(input_file)
        return input_file, []

    if task_type == "transcode":
        input_file = _build_encoded_derivative_path(source_id, "h264")
        _ensure_readable_file(input_file)
        return input_file, []

    raise ValueError(f"Unsupported task_type: {task_type}")


def build_ffmpeg_command(
    preset: dict,
    input_file: str,
    input_pre_args: List[str],
    output_file: Optional[str],
    output_mode: str,
    stream_loop_value: int,
    duration_s: Optional[float],
) -> List[str]:
    cmd = ["ffmpeg", "-hide_banner", "-y", "-nostdin"]
    cmd.extend(input_pre_args)
    if duration_s is not None:
        cmd.extend(["-t", str(duration_s)])

    # FFmpeg native meaning:
    # 0 -> normal single pass; 1 -> one extra repeat; 2 -> two extra repeats.
    if preset["task_type"] in {"decode", "transcode"} and stream_loop_value > 0:
        cmd.extend(["-stream_loop", str(stream_loop_value)])

    cmd.extend(["-i", input_file])
    cmd.append("-an")

    if preset["task_type"] == "decode":
        cmd.extend(["-f", "null", "-"])
        return cmd

    cmd.extend(codec_args(preset["output_codec"]))
    if output_mode == "file":
        if not output_file:
            raise ValueError("output_file is required for encode/transcode file output.")
        cmd.append(output_file)
    else:
        cmd.extend(["-f", "null", "-"])
    return cmd


def print_source_menu() -> List[Tuple[int, str]]:
    print("\n=== Source Videos ===")
    entries: List[Tuple[int, str]] = []
    for idx, (source_id, source_cfg) in enumerate(SOURCE_VIDEOS.items(), start=1):
        print(
            f"  {idx:2d}. {source_id} "
            f"(dataset={source_cfg.get('source_dataset', '')}, "
            f"res={source_cfg.get('resolution', '')})"
        )
        entries.append((idx, source_id))
    return entries


def print_experiment_menu() -> List[Tuple[int, dict]]:
    print("\n=== Experiments ===")
    entries: List[Tuple[int, dict]] = []
    all_exps = _all_experiments()
    for idx, preset in enumerate(all_exps, start=1):
        print(f"  {idx:2d}. {preset['experiment_key']}")
        entries.append((idx, preset))
    return entries


def parse_single_index(raw: str, entries: List[Tuple[int, Any]]) -> Optional[Any]:
    text = raw.strip().lower()
    if text in {"q", "quit", "exit"}:
        return None
    try:
        idx = int(text)
    except ValueError:
        return ""
    index_map = {i: value for i, value in entries}
    return index_map.get(idx, "")


def parse_multi_indexes(raw: str, entries: List[Tuple[int, Any]]) -> Optional[List[Any]]:
    text = raw.strip().lower()
    if text in {"q", "quit", "exit"}:
        return None
    if text == "all":
        return [value for _, value in entries]

    index_map = {idx: value for idx, value in entries}
    chosen: List[Any] = []
    try:
        parts = [p.strip() for p in raw.replace(" ", "").split(",") if p.strip()]
        for p in parts:
            idx = int(p)
            if idx not in index_map:
                raise ValueError
            chosen.append(index_map[idx])
    except ValueError:
        return []

    unique: List[Any] = []
    seen = set()
    for item in chosen:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def prompt_int(prompt: str, default: int) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    print("Invalid input; using default.")
    return default


def prompt_nonneg_int(prompt: str, default: int) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        if value >= 0:
            return value
    except ValueError:
        pass
    print("Invalid input; using default.")
    return default


def prompt_nonneg_float(prompt: str, default: float) -> float:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        if value >= 0:
            return value
    except ValueError:
        pass
    print("Invalid input; using default.")
    return default


def prompt_duration(default_value: Optional[float]) -> Optional[float]:
    default_label = "full" if default_value is None else str(default_value)
    raw = input(f"Duration override in seconds [Enter={default_label}]: ").strip()
    if not raw:
        return default_value
    if raw.lower() in {"full", "none", "0"}:
        return None
    try:
        value = float(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    print("Invalid input; using default duration.")
    return default_value


def prompt_run_limit_mode(default_mode: str = "full_run") -> str:
    raw = input(f"Run limit mode (full_run/fixed_runtime) [{default_mode}]: ").strip().lower()
    if not raw:
        return default_mode
    if raw in {"f", "full", "full_run"}:
        return "full_run"
    if raw in {"t", "fixed", "timeout", "fixed_runtime"}:
        return "fixed_runtime"
    print("Invalid mode; using full_run.")
    return "full_run"


def prompt_max_wall_time_s(default_value: float = 60.0) -> float:
    raw = input(f"Max wall-clock runtime in seconds [{default_value}]: ").strip()
    if not raw:
        return default_value
    try:
        value = float(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    print("Invalid value; using default.")
    return default_value


def prompt_batch_mode() -> str:
    print("\n=== Batch Mode ===")
    print("  1. single_task")
    print("  2. family_batch_one_source")
    print("  3. family_batch_multi_source")
    raw = input("Select mode [1]: ").strip().lower()
    if not raw or raw == "1" or raw == "single_task":
        return "single_task"
    if raw in {"2", "family_batch_one_source"}:
        return "family_batch_one_source"
    if raw in {"3", "family_batch_multi_source"}:
        return "family_batch_multi_source"
    print("Invalid mode; using single_task.")
    return "single_task"


def prompt_family() -> str:
    print("\n=== Task Family ===")
    print("  1. decode")
    print("  2. encode")
    print("  3. transcode")
    raw = input("Select family [1]: ").strip().lower()
    if not raw or raw in {"1", "decode"}:
        return "decode"
    if raw in {"2", "encode"}:
        return "encode"
    if raw in {"3", "transcode"}:
        return "transcode"
    print("Invalid family; using decode.")
    return "decode"


def collect_source_settings(source_id: str, default_notes: str) -> SourceBatchSettings:
    print(f"\n--- Settings for {source_id} ---")
    start_idx = prompt_int("Start repetition index", 1)
    rep_count = prompt_int("Repetition count", 1)
    duration = prompt_duration(DEFAULT_DURATION_SECONDS)
    stream_loop = prompt_nonneg_int("ffmpeg_stream_loop", DEFAULT_STREAM_LOOP)
    cooldown_reps = prompt_nonneg_float("Cooldown seconds between repetitions", 0.0)
    cooldown_tasks = prompt_nonneg_float("Cooldown seconds between task changes", 0.0)
    notes_raw = input(f"Notes [Enter={default_notes!r}]: ").strip()
    notes = notes_raw if notes_raw else default_notes
    return SourceBatchSettings(
        start_repetition_index=start_idx,
        repetition_count=rep_count,
        duration_override_s=duration,
        stream_loop_value=stream_loop,
        cooldown_between_reps_s=cooldown_reps,
        cooldown_between_tasks_s=cooldown_tasks,
        notes=notes,
    )


def _run_one_experiment_rep(
    source_id: str,
    source_cfg: dict,
    family_name: str,
    preset: dict,
    repetition_index: int,
    settings: SourceBatchSettings,
    batch_mode: str,
    source_order_index: int,
    source_count_total: int,
    cooldown_between_sources_s: float,
    run_limit_mode: str,
    max_wall_time_s: Optional[float],
) -> str:
    safe_source = sanitize_filename_component(source_id, "source")
    safe_family = sanitize_filename_component(family_name, "family")
    safe_experiment = sanitize_filename_component(preset["experiment_key"], "experiment")

    trace_dir = safe_mkdir(TRACE_DIR / "ffmpeg_batch" / safe_source / safe_family / safe_experiment)
    log_dir = safe_mkdir(LOG_DIR / "ffmpeg_batch" / safe_source / safe_family / safe_experiment)
    output_dir = safe_mkdir(
        TRACE_DIR / "ffmpeg_batch_outputs" / safe_source / safe_family / safe_experiment
    )

    run_id = make_run_id(f"{safe_source}_{safe_experiment}_rep{repetition_index}")
    run_stem = f"trace_{safe_source}__{safe_experiment}__rep{repetition_index}_{run_id}"

    csv_path = trace_dir / f"{run_stem}.csv"
    json_path = trace_dir / f"{run_stem}.json"
    log_path = log_dir / f"{run_stem}.log"

    output_mode = _planned_output_mode(preset["task_type"])
    output_file = ""
    if output_mode == "file":
        output_file = str(
            output_dir / f"{safe_source}__{safe_experiment}__rep{repetition_index}_{run_id}.{ENCODE_OUTPUT_EXT.lstrip('.')}"
        )

    applied_stream_loop = _applied_stream_loop(preset["task_type"], settings.stream_loop_value)

    reader = RAPLReader()
    sampler = PowerSampler(
        reader=reader,
        sample_interval_ms=SAMPLING_INTERVAL_MS,
        run_id=run_id,
        workload=preset["experiment_key"],
        source_id=source_id,
        source_dataset=str(source_cfg.get("source_dataset", "")),
        app_name="ffmpeg",
        task_type=preset["task_type"],
        is_video_workload=True,
        input_codec=preset["input_codec"],
        output_codec=preset["output_codec"],
        resolution=str(source_cfg.get("resolution", "")),
        output_mode=output_mode,
        ffmpeg_stream_loop=applied_stream_loop,
    )

    status = "completed"
    error_message = ""
    exit_code: Optional[int] = None
    terminated_early = False
    completed_normally = False
    actual_wall_time_s = 0.0
    command: List[str] = []
    process: Optional[subprocess.Popen] = None
    input_file = ""
    input_pre_args: List[str] = []

    start_wall = datetime.now().isoformat(timespec="seconds")
    start_monotonic = time.monotonic()

    try:
        input_file, input_pre_args = _resolve_experiment_input(source_id, source_cfg, preset)
        command = build_ffmpeg_command(
            preset=preset,
            input_file=input_file,
            input_pre_args=input_pre_args,
            output_file=output_file or None,
            output_mode=output_mode,
            stream_loop_value=applied_stream_loop,
            duration_s=settings.duration_override_s,
        )

        append_log_line(log_path, f"Batch mode: {batch_mode}")
        append_log_line(log_path, f"Family: {family_name}")
        append_log_line(log_path, f"Source order: {source_order_index}/{source_count_total}")
        append_log_line(log_path, f"Run started for rep{repetition_index}")
        append_log_line(log_path, f"Run limit mode: {run_limit_mode}")
        append_log_line(log_path, f"Max wall time (s): {max_wall_time_s if run_limit_mode == 'fixed_runtime' else ''}")
        append_log_line(log_path, f"Command: {shlex.join(command)}")
        append_log_line(log_path, f"Available RAPL domains: {reader.available_domains()}")

        sampler.set_phase("warmup")
        sampler.start()
        wait_seconds(WARMUP_SECONDS)

        sampler.set_phase("active")
        with open(log_path, "a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            ffmpeg_start = time.monotonic()

            if run_limit_mode == "fixed_runtime" and max_wall_time_s is not None:
                while True:
                    poll_code = process.poll()
                    elapsed = time.monotonic() - ffmpeg_start
                    if poll_code is not None:
                        exit_code = poll_code
                        break
                    if elapsed >= max_wall_time_s:
                        terminated_early = True
                        msg = "FFmpeg stopped after reaching wall-clock limit"
                        print(msg)
                        append_log_line(log_path, msg)
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=3)
                        exit_code = process.returncode
                        break
                    time.sleep(0.2)
            else:
                exit_code = process.wait()

            actual_wall_time_s = round(time.monotonic() - ffmpeg_start, 3)

        completed_normally = (not terminated_early) and (exit_code == 0)
        if (not terminated_early) and exit_code != 0:
            status = "error"
            error_message = f"ffmpeg exited with code {exit_code}"

        sampler.set_phase("cooldown")
        wait_seconds(COOLDOWN_SECONDS)
    except KeyboardInterrupt:
        status = "interrupted"
        error_message = "KeyboardInterrupt"
        append_log_line(log_path, "KeyboardInterrupt received. Stopping run.")
        exit_code = _stop_process(process)
        completed_normally = False
    except Exception as exc:
        status = "error"
        error_message = str(exc)
        append_log_line(log_path, f"ERROR: {exc}")
        exit_code = _stop_process(process)
        completed_normally = False
    finally:
        sampler.stop(status=status)
        samples = sampler.samples
        for row in samples:
            row["run_limit_mode"] = run_limit_mode
            row["terminated_early"] = terminated_early
        end_wall = datetime.now().isoformat(timespec="seconds")
        total_elapsed = time.monotonic() - start_monotonic

        metadata = {
            "run_id": run_id,
            "workload": preset["experiment_key"],
            "source_id": source_id,
            "source_dataset": str(source_cfg.get("source_dataset", "")),
            "master_path": str(source_cfg.get("master_path", "")),
            "master_format": str(source_cfg.get("master_format", "")),
            "start_time": start_wall,
            "end_time": end_wall,
            "total_elapsed_s": round(total_elapsed, 3),
            "total_samples": len(samples),
            "sample_interval_ms": SAMPLING_INTERVAL_MS,
            "notes": settings.notes,
            "status": status,
            "error_message": error_message,
            "experiment_key": preset["experiment_key"],
            "ffmpeg_command": shlex.join(command) if command else "",
            "input_file": input_file,
            "output_file": output_file,
            "task_type": preset["task_type"],
            "input_codec": preset["input_codec"],
            "output_codec": preset["output_codec"],
            "resolution": str(source_cfg.get("resolution", "")),
            "output_mode": output_mode,
            "ffmpeg_stream_loop": applied_stream_loop,
            "run_limit_mode": run_limit_mode,
            "max_wall_time_s": max_wall_time_s if run_limit_mode == "fixed_runtime" else "",
            "actual_wall_time_s": actual_wall_time_s,
            "terminated_early": terminated_early,
            "completed_normally": completed_normally,
            "run_mode": "auto",
            "batch_mode": batch_mode,
            "family_name": family_name,
            "source_order_index": source_order_index,
            "cooldown_between_reps_s": settings.cooldown_between_reps_s,
            "cooldown_between_tasks_s": settings.cooldown_between_tasks_s,
            "cooldown_between_sources_s": cooldown_between_sources_s,
            "repetition_index": repetition_index,
            "exit_code": exit_code,
        }
        save_csv(samples, csv_path)
        save_json(metadata, json_path)
        append_log_line(log_path, f"Run completed with status={status}, exit_code={exit_code}")

    print(f"Saved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved LOG:  {log_path}")
    return status


def _execute_source_family(
    source_id: str,
    source_cfg: dict,
    family_name: str,
    presets: List[dict],
    settings: SourceBatchSettings,
    batch_mode: str,
    source_order_index: int,
    source_count_total: int,
    cooldown_between_sources_s: float,
    run_limit_mode: str,
    max_wall_time_s: Optional[float],
) -> str:
    for task_idx, preset in enumerate(presets):
        print(f"=== Source {source_id} | Task {preset['experiment_key']} ===")
        for rep_offset in range(settings.repetition_count):
            rep_index = settings.start_repetition_index + rep_offset
            print(f"--- Repetition rep{rep_index} ---")
            status = _run_one_experiment_rep(
                source_id=source_id,
                source_cfg=source_cfg,
                family_name=family_name,
                preset=preset,
                repetition_index=rep_index,
                settings=settings,
                batch_mode=batch_mode,
                source_order_index=source_order_index,
                source_count_total=source_count_total,
                cooldown_between_sources_s=cooldown_between_sources_s,
                run_limit_mode=run_limit_mode,
                max_wall_time_s=max_wall_time_s,
            )
            if status == "interrupted":
                return status
            if rep_offset < settings.repetition_count - 1 and settings.cooldown_between_reps_s > 0:
                print(f"Waiting {settings.cooldown_between_reps_s}s between repetitions...")
                wait_seconds(settings.cooldown_between_reps_s)

        if task_idx < len(presets) - 1 and settings.cooldown_between_tasks_s > 0:
            print(f"Waiting {settings.cooldown_between_tasks_s}s before next task...")
            wait_seconds(settings.cooldown_between_tasks_s)

    return "completed"


def _print_summary(
    batch_mode: str,
    family_name: str,
    ordered_sources: List[str],
    source_settings: Dict[str, SourceBatchSettings],
    cooldown_between_sources_s: float,
    run_limit_mode: str,
    max_wall_time_s: Optional[float],
) -> None:
    print("\n=== Batch Summary ===")
    print(f"Mode: {batch_mode}")
    print(f"Family: {family_name}")
    print(f"Run limit mode: {run_limit_mode}")
    print(f"Max wall-clock time (s): {max_wall_time_s if run_limit_mode == 'fixed_runtime' else ''}")
    print(f"Sources in order: {', '.join(ordered_sources)}")
    print(f"WRITE_REAL_OUTPUT: {WRITE_REAL_OUTPUT} (encode/transcode)")
    print(f"Cooldown between sources: {cooldown_between_sources_s}s")

    for idx, source_id in enumerate(ordered_sources, start=1):
        cfg = SOURCE_VIDEOS[source_id]
        s = source_settings[source_id]
        print(f"\nSource {idx}: {source_id}")
        print(f"  dataset: {cfg.get('source_dataset', '')}")
        print(f"  resolution: {cfg.get('resolution', '')}")
        print(f"  repetition range: {s.repetition_range_text()}")
        print(f"  duration override: {s.duration_override_s if s.duration_override_s is not None else 'full input'}")
        print(f"  ffmpeg_stream_loop: {s.stream_loop_value}")
        print(f"  cooldown_between_reps_s: {s.cooldown_between_reps_s}")
        print(f"  cooldown_between_tasks_s: {s.cooldown_between_tasks_s}")
        print(f"  notes: {s.notes}")


def main() -> None:
    if not shutil.which("ffmpeg"):
        print("Error: ffmpeg is not installed or not in PATH.")
        return

    print("FFmpeg batch power trace collector\n")
    print(f"VIDEO_DIR: {VIDEO_DIR}")
    print(f"TRACE_DIR: {TRACE_DIR}")
    print(f"LOG_DIR:   {LOG_DIR}")

    try:
        batch_mode = prompt_batch_mode()

        source_entries = print_source_menu()
        selected_sources: List[str] = []
        family_name = "decode"
        selected_presets: Dict[str, List[dict]] = {}
        source_settings: Dict[str, SourceBatchSettings] = {}
        cooldown_between_sources_s = 0.0
        run_limit_mode = "full_run"
        max_wall_time_s: Optional[float] = None

        if batch_mode == "single_task":
            while True:
                raw = input("\nSelect one source (number, or q): ")
                source = parse_single_index(raw, source_entries)
                if source is None:
                    print("Exiting.")
                    return
                if source:
                    selected_sources = [source]
                    break
                print("Invalid source selection.")

            exp_entries = print_experiment_menu()
            while True:
                raw = input("\nSelect one experiment (number, or q): ")
                preset = parse_single_index(raw, exp_entries)
                if preset is None:
                    print("Exiting.")
                    return
                if preset:
                    family_name = preset["task_type"]
                    selected_presets[selected_sources[0]] = [preset]
                    break
                print("Invalid experiment selection.")

            run_limit_mode = prompt_run_limit_mode("full_run")
            if run_limit_mode == "fixed_runtime":
                max_wall_time_s = prompt_max_wall_time_s(60.0)
                print(
                    "Fixed-runtime mode enabled: "
                    f"max wall-clock time = {max_wall_time_s} s"
                )

            source_settings[selected_sources[0]] = collect_source_settings(
                selected_sources[0], DEFAULT_NOTES
            )

        elif batch_mode == "family_batch_one_source":
            while True:
                raw = input("\nSelect one source (number, or q): ")
                source = parse_single_index(raw, source_entries)
                if source is None:
                    print("Exiting.")
                    return
                if source:
                    selected_sources = [source]
                    break
                print("Invalid source selection.")

            family_name = prompt_family()
            selected_presets[selected_sources[0]] = EXPERIMENT_FAMILIES[family_name]

            run_limit_mode = prompt_run_limit_mode("full_run")
            if run_limit_mode == "fixed_runtime":
                max_wall_time_s = prompt_max_wall_time_s(60.0)
                print(
                    "Fixed-runtime mode enabled: "
                    f"max wall-clock time = {max_wall_time_s} s"
                )

            source_settings[selected_sources[0]] = collect_source_settings(
                selected_sources[0], DEFAULT_NOTES
            )

        else:
            while True:
                raw = input("\nSelect sources (e.g. 1,3,4), 'all', or q: ")
                sources = parse_multi_indexes(raw, source_entries)
                if sources is None:
                    print("Exiting.")
                    return
                if sources:
                    selected_sources = sources
                    break
                print("Invalid source selection.")

            family_name = prompt_family()
            for source_id in selected_sources:
                selected_presets[source_id] = EXPERIMENT_FAMILIES[family_name]

            run_limit_mode = prompt_run_limit_mode("full_run")
            if run_limit_mode == "fixed_runtime":
                max_wall_time_s = prompt_max_wall_time_s(60.0)
                print(
                    "Fixed-runtime mode enabled: "
                    f"max wall-clock time = {max_wall_time_s} s"
                )

            for source_id in selected_sources:
                source_settings[source_id] = collect_source_settings(source_id, DEFAULT_NOTES)

            cooldown_between_sources_s = prompt_nonneg_float(
                "Cooldown seconds between sources",
                0.0,
            )

        _print_summary(
            batch_mode=batch_mode,
            family_name=family_name,
            ordered_sources=selected_sources,
            source_settings=source_settings,
            cooldown_between_sources_s=cooldown_between_sources_s,
            run_limit_mode=run_limit_mode,
            max_wall_time_s=max_wall_time_s,
        )
        proceed = input("\nProceed? [y/N]: ").strip().lower()
        if proceed not in {"y", "yes"}:
            print("Cancelled.")
            return

        for source_idx, source_id in enumerate(selected_sources, start=1):
            source_cfg = SOURCE_VIDEOS[source_id]
            presets = selected_presets[source_id]
            settings = source_settings[source_id]

            status = _execute_source_family(
                source_id=source_id,
                source_cfg=source_cfg,
                family_name=family_name,
                presets=presets,
                settings=settings,
                batch_mode=batch_mode,
                source_order_index=source_idx,
                source_count_total=len(selected_sources),
                cooldown_between_sources_s=cooldown_between_sources_s,
                run_limit_mode=run_limit_mode,
                max_wall_time_s=max_wall_time_s,
            )
            if status == "interrupted":
                print("Interrupted by user. Partial data was saved.")
                return

            if source_idx < len(selected_sources) and cooldown_between_sources_s > 0:
                print(f"Waiting {cooldown_between_sources_s}s before next source...")
                wait_seconds(cooldown_between_sources_s)

        print("\nBatch completed.")
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")


if __name__ == "__main__":
    main()
