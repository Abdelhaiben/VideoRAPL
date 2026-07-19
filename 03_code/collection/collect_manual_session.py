#!/usr/bin/env python3
"""Session-oriented manual workload collector for Intel RAPL traces."""

from __future__ import annotations

# VIDEORAPL_STATIC_HELP_GUARD
import sys
if any(argument in {'-h', '--help'} for argument in sys.argv[1:]):
    print('Collect manual-session RAPL traces. Configure VIDEORAPL_DATA_ROOT; collection requires Linux RAPL access and the pinned environment.')
    raise SystemExit(0)

import multiprocessing as mp
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from rapl_utils import (
    PowerSampler,
    RAPLReader,
    append_log_line,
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
TRACE_DIR = DATA_ROOT / "raw" / "manual_sessions"
LOG_DIR = DATA_ROOT / "metadata" / "collection_logs" / "manual_sessions"

SAMPLING_INTERVAL_MS = 100
WARMUP_SECONDS = 10
DEFAULT_ACTIVE_DURATION_SECONDS = 30
COOLDOWN_SECONDS = 10
DEFAULT_NOTES = "manual session workload"

USE_WORKLOAD_SUBFOLDERS = False
USE_RESOLUTION_SUBFOLDERS = False

ENABLE_CPU_STRESS = False
STRESS_WORKERS = 4


WORKLOAD_CHOICES = [
    "browser",
    "idle",
    "vpn_on",
    "twitch_stream",
    "tiktok_stream",
    "youtube_video",
    "vlc_playback",
]


def wait_seconds(seconds: float) -> None:
    if seconds <= 0:
        return
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(min(0.2, end - time.monotonic()))


def _busy_loop(stop_event: mp.Event) -> None:
    x = 0
    while not stop_event.is_set():
        x = (x + 1) % 1_000_000


def _stop_subprocess(process: Optional[subprocess.Popen]) -> None:
    if not process or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)


def _start_python_stress(workers: int, log_path: Path) -> Dict[str, object]:
    append_log_line(log_path, "Using Python busy-loop fallback.")
    stop_event = mp.Event()
    processes = []
    for _ in range(workers):
        proc = mp.Process(target=_busy_loop, args=(stop_event,), daemon=True)
        proc.start()
        processes.append(proc)
    return {"mode": "python", "stop_event": stop_event, "processes": processes}


def start_cpu_stress(active_duration_s: float, workers: int, log_path: Path) -> Dict[str, object]:
    workers = max(1, int(workers))
    stress_ng = shutil.which("stress-ng")
    if stress_ng:
        timeout_s = max(1, int(active_duration_s))
        cmd = [stress_ng, "--cpu", str(workers), "--timeout", f"{timeout_s}s"]
        append_log_line(log_path, f"Starting stress-ng: {' '.join(cmd)}")
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"mode": "stress-ng", "process": process}
        except OSError as exc:
            append_log_line(log_path, f"Failed to start stress-ng ({exc}).")

    append_log_line(log_path, "stress-ng not found or failed to start.")
    return _start_python_stress(workers, log_path)


def stop_cpu_stress(controller: Optional[Dict[str, object]], log_path: Path) -> None:
    if not controller:
        return

    mode = controller.get("mode")
    if mode == "stress-ng":
        process = controller.get("process")
        if isinstance(process, subprocess.Popen):
            _stop_subprocess(process)
        append_log_line(log_path, "Stopped stress-ng.")
        return

    if mode == "python":
        stop_event = controller.get("stop_event")
        processes = controller.get("processes", [])
        if hasattr(stop_event, "set"):
            stop_event.set()
        for proc in processes:
            if isinstance(proc, mp.Process):
                proc.join(timeout=2)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2)
        append_log_line(log_path, "Stopped Python busy-loop stress workers.")


def prompt_choice(title: str, options: list[str], default_index: int = 0) -> str:
    print(f"\n{title}")
    for idx, value in enumerate(options, start=1):
        print(f"  {idx}. {value}")

    default_value = options[default_index]
    raw = input(f"Select option [default: {default_value}]: ").strip()
    if not raw:
        return default_value

    try:
        num = int(raw)
        if 1 <= num <= len(options):
            return options[num - 1]
    except ValueError:
        pass

    if raw in options:
        return raw

    print(f"Invalid selection; using default: {default_value}")
    return default_value


def prompt_positive_int(label: str, default: int = 1) -> int:
    raw = input(f"{label} [default: {default}]: ").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    print(f"Invalid value; using default: {default}")
    return default


def prompt_float(label: str, default: float) -> float:
    raw = input(f"{label} [default: {default}]: ").strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
        if value >= 0:
            return value
    except ValueError:
        pass
    print(f"Invalid value; using default: {default}")
    return float(default)


def _base_metadata(workload: str) -> Dict[str, object]:
    if workload == "browser":
        return {
            "workload": "firefox_open",
            "app_name": "firefox",
            "task_type": "idle",
            "is_video_workload": False,
            "source_id": "browser_open",
            "source_dataset": "manual_system",
            "input_codec": "not_applicable",
            "output_codec": "not_applicable",
            "resolution": "not_applicable",
        }
    if workload == "idle":
        return {
            "workload": "idle",
            "app_name": "system",
            "task_type": "idle",
            "is_video_workload": False,
            "source_id": "idle",
            "source_dataset": "manual_system",
            "input_codec": "not_applicable",
            "output_codec": "not_applicable",
            "resolution": "not_applicable",
        }
    if workload == "vpn_on":
        return {
            "workload": "vpn_on",
            "app_name": "",
            "task_type": "manual",
            "is_video_workload": False,
            "source_id": "idle_vpn_on",
            "source_dataset": "manual_system",
            "input_codec": "not_applicable",
            "output_codec": "not_applicable",
            "resolution": "not_applicable",
        }
    if workload == "twitch_stream":
        return {
            "workload": "twitch_stream",
            "app_name": "browser",
            "task_type": "streaming",
            "is_video_workload": True,
            "source_id": "twitch_stream",
            "source_dataset": "online_platform",
            "input_codec": "unknown",
            "output_codec": "not_applicable",
            "resolution": "unknown",
        }
    if workload == "tiktok_stream":
        return {
            "workload": "tiktok_stream",
            "app_name": "browser",
            "task_type": "streaming",
            "is_video_workload": True,
            "source_id": "tiktok",
            "source_dataset": "online_platform",
            "input_codec": "unknown",
            "output_codec": "not_applicable",
            "resolution": "unknown",
        }
    if workload == "youtube_video":
        return {
            "workload": "youtube_video",
            "app_name": "browser",
            "task_type": "streaming",
            "is_video_workload": True,
            "source_id": "youtube",
            "source_dataset": "online_platform",
            "input_codec": "unknown",
            "output_codec": "not_applicable",
            "resolution": "1080p",
        }
    if workload == "vlc_playback":
        return {
            "workload": "vlc_playback",
            "app_name": "vlc",
            "task_type": "playback",
            "is_video_workload": True,
            "source_id": "local_video",
            "source_dataset": "local_playback",
            "input_codec": "h264",
            "output_codec": "not_applicable",
            "resolution": "1080p",
        }
    raise ValueError(f"Unsupported workload: {workload}")


def build_manual_metadata() -> Dict[str, object]:
    selected_workload = prompt_choice("Select manual workload:", WORKLOAD_CHOICES, default_index=0)
    metadata = _base_metadata(selected_workload)

    if selected_workload == "youtube_video":
        metadata["resolution"] = prompt_choice(
            "Select YouTube resolution:",
            ["1080p", "1440p", "4k"],
            default_index=0,
        )

    if selected_workload == "vlc_playback":
        metadata["resolution"] = prompt_choice(
            "Select VLC playback resolution:",
            ["720p", "1080p", "4k"],
            default_index=1,
        )
        metadata["input_codec"] = prompt_choice(
            "Select VLC input codec:",
            ["h264", "hevc", "vp9", "av1"],
            default_index=0,
        )

    return metadata


def build_run_id_base(metadata: Dict[str, object]) -> str:
    workload = str(metadata.get("workload", "manual"))
    resolution = str(metadata.get("resolution", "not_applicable"))
    codec = str(metadata.get("input_codec", "not_applicable"))

    if workload == "firefox_open":
        return "browser_open"
    if workload == "idle":
        return "idle"
    if workload == "vpn_on":
        return "idle_vpn_on"
    if workload == "twitch_stream":
        return "twitch_stream"
    if workload == "tiktok_stream":
        return "tiktok"
    if workload == "youtube_video":
        return sanitize_filename_component(f"youtube_{resolution}", "youtube")
    if workload == "vlc_playback":
        return sanitize_filename_component(f"vlc_{resolution}_{codec}", "vlc")
    return sanitize_filename_component(workload, "manual")


def build_output_label(metadata: Dict[str, object]) -> str:
    workload = str(metadata.get("workload", "manual"))
    label_map = {
        "firefox_open": "browser_open",
        "idle": "idle",
        "vpn_on": "vpn_on",
        "twitch_stream": "twitch_stream",
        "tiktok_stream": "tiktok_stream",
        "youtube_video": "youtube_stream",
        "vlc_playback": "VLC",
    }
    return label_map.get(workload, sanitize_filename_component(workload, "manual"))


def make_session_run_id(base_label: str, session_index: int) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = sanitize_filename_component(base_label, "session")
    return f"{safe_label}__session{session_index}__{stamp}"


def resolve_output_dirs(workload_name: str, resolution: str) -> tuple[Path, Path]:
    trace_dir = safe_mkdir(TRACE_DIR / "manual")
    log_dir = safe_mkdir(LOG_DIR / "manual")

    if not USE_WORKLOAD_SUBFOLDERS:
        return trace_dir, log_dir

    workload_folder = sanitize_filename_component(workload_name, "workload")
    trace_dir = safe_mkdir(trace_dir / workload_folder)
    log_dir = safe_mkdir(log_dir / workload_folder)

    if (
        USE_RESOLUTION_SUBFOLDERS
        and workload_name in {"youtube_video", "vlc_playback"}
        and resolution not in {"", "not_applicable"}
    ):
        resolution_folder = sanitize_filename_component(resolution, "res")
        trace_dir = safe_mkdir(trace_dir / resolution_folder)
        log_dir = safe_mkdir(log_dir / resolution_folder)

    return trace_dir, log_dir


def print_run_plan(
    metadata: Dict[str, object],
    run_id: str,
    active_duration_s: float,
    notes: str,
    csv_path: Path,
    json_path: Path,
    log_path: Path,
) -> None:
    print("\nManual session collector\n")
    print(f"run_id: {run_id}")
    print(f"workload: {metadata['workload']}")
    print(f"source_id: {metadata['source_id']}")
    print(f"source_dataset: {metadata['source_dataset']}")
    print(f"app_name: {metadata['app_name']}")
    print(f"task_type: {metadata['task_type']}")
    print(f"is_video_workload: {metadata['is_video_workload']}")
    print(f"input_codec: {metadata['input_codec']}")
    print(f"output_codec: {metadata['output_codec']}")
    print(f"resolution: {metadata['resolution']}")
    print("output_mode: screen")
    print("ffmpeg_stream_loop: not_applicable")
    print("run_limit_mode: not_applicable")
    print("terminated_early: False")
    print(f"sampling_interval_ms: {SAMPLING_INTERVAL_MS}")
    print(f"warmup_s: {WARMUP_SECONDS}")
    print(f"active_duration_s: {active_duration_s}")
    print(f"cooldown_s: {COOLDOWN_SECONDS}")
    print(f"notes: {notes}")
    print(f"csv_output: {csv_path}")
    print(f"json_output: {json_path}")
    print(f"log_output: {log_path}")


def main() -> None:
    metadata = build_manual_metadata()
    session_index = prompt_positive_int("Enter session/run number", default=1)
    active_duration_s = prompt_float("Enter active duration in seconds", DEFAULT_ACTIVE_DURATION_SECONDS)
    notes_raw = input(f"Notes [default: {DEFAULT_NOTES}]: ").strip()
    notes = notes_raw or DEFAULT_NOTES

    run_id_base = build_run_id_base(metadata)
    output_label = build_output_label(metadata)
    run_id = make_session_run_id(run_id_base, session_index)

    trace_dir, log_dir = resolve_output_dirs(str(metadata["workload"]), str(metadata["resolution"]))
    stem = f"trace_{output_label}_{session_index}"
    csv_path = trace_dir / f"{stem}.csv"
    json_path = trace_dir / f"{stem}.json"
    log_path = log_dir / f"{stem}.log"

    print_run_plan(metadata, run_id, active_duration_s, notes, csv_path, json_path, log_path)
    input("\nPress Enter to start collection...")

    reader = RAPLReader()
    sampler = PowerSampler(
        reader=reader,
        sample_interval_ms=SAMPLING_INTERVAL_MS,
        run_id=run_id,
        workload=str(metadata["workload"]),
        source_id=str(metadata["source_id"]),
        source_dataset=str(metadata["source_dataset"]),
        app_name=str(metadata["app_name"]),
        task_type=str(metadata["task_type"]),
        is_video_workload=bool(metadata["is_video_workload"]),
        input_codec=str(metadata["input_codec"]),
        output_codec=str(metadata["output_codec"]),
        resolution=str(metadata["resolution"]),
        output_mode="screen",
        ffmpeg_stream_loop="not_applicable",
        run_limit_mode="not_applicable",
        terminated_early=False,
    )

    status = "completed"
    error_message = ""
    stress_controller: Optional[Dict[str, object]] = None
    start_wall = datetime.now().isoformat(timespec="seconds")
    start_monotonic = time.monotonic()

    append_log_line(log_path, f"Run started for workload={metadata['workload']}")
    append_log_line(log_path, f"Available RAPL domains: {reader.available_domains()}")

    try:
        sampler.set_phase("warmup")
        sampler.start()
        wait_seconds(WARMUP_SECONDS)

        sampler.set_phase("active")
        if ENABLE_CPU_STRESS:
            stress_controller = start_cpu_stress(active_duration_s, STRESS_WORKERS, log_path)
        wait_seconds(active_duration_s)

        stop_cpu_stress(stress_controller, log_path)
        stress_controller = None

        sampler.set_phase("cooldown")
        wait_seconds(COOLDOWN_SECONDS)
    except KeyboardInterrupt:
        status = "interrupted"
        error_message = "KeyboardInterrupt"
        append_log_line(log_path, "KeyboardInterrupt received.")
    except Exception as exc:
        status = "error"
        error_message = str(exc)
        append_log_line(log_path, f"ERROR: {exc}")
    finally:
        stop_cpu_stress(stress_controller, log_path)
        sampler.stop(status=status)
        samples = sampler.samples
        end_wall = datetime.now().isoformat(timespec="seconds")
        total_elapsed_s = time.monotonic() - start_monotonic

        run_metadata = {
            "run_id": run_id,
            "session_index": session_index,
            "workload": metadata["workload"],
            "source_id": metadata["source_id"],
            "source_dataset": metadata["source_dataset"],
            "start_time": start_wall,
            "end_time": end_wall,
            "total_elapsed_s": round(total_elapsed_s, 3),
            "total_samples": len(samples),
            "sample_interval_ms": SAMPLING_INTERVAL_MS,
            "notes": notes,
            "status": status,
            "error_message": error_message,
            "app_name": metadata["app_name"],
            "task_type": metadata["task_type"],
            "is_video_workload": metadata["is_video_workload"],
            "input_codec": metadata["input_codec"],
            "output_codec": metadata["output_codec"],
            "resolution": metadata["resolution"],
            "output_mode": "screen",
            "ffmpeg_stream_loop": "not_applicable",
            "run_limit_mode": "not_applicable",
            "terminated_early": False,
            "active_duration_s": active_duration_s,
            "warmup_s": WARMUP_SECONDS,
            "cooldown_s": COOLDOWN_SECONDS,
            "enable_cpu_stress": ENABLE_CPU_STRESS,
            "stress_workers": STRESS_WORKERS if ENABLE_CPU_STRESS else 0,
        }

        save_csv(samples, csv_path)
        save_json(run_metadata, json_path)
        append_log_line(log_path, f"Run finished with status={status}")

    print("\nCollection finished.")
    print(f"Saved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved LOG:  {log_path}")


if __name__ == "__main__":
    main()
