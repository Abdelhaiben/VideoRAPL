"""Shared helpers for collecting Intel RAPL power traces.

This module keeps all common logic for:
- Reading RAPL energy counters from sysfs
- Sampling power and system telemetry in a background thread
- Saving CSV/JSON outputs
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import psutil


RAPL_DOMAINS = ("pkg", "core", "uncore", "dram")


SAMPLE_COLUMNS = [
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


RAPL_DOMAIN_PATHS = {
    "pkg": "/sys/class/powercap/intel-rapl:0/energy_uj",
    "core": "/sys/class/powercap/intel-rapl:0:0/energy_uj",
    "uncore": "/sys/class/powercap/intel-rapl:0:1/energy_uj",
    "dram": "/sys/class/powercap/intel-rapl:0:2/energy_uj",
}


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value


def safe_mkdir(path: Path | str) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def save_csv(rows: List[dict], csv_path: Path | str) -> None:
    csv_path = Path(csv_path)
    safe_mkdir(csv_path.parent)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for row in rows:
            normalized = {col: _csv_value(row.get(col, "")) for col in SAMPLE_COLUMNS}
            writer.writerow(normalized)


def save_json(payload: dict, json_path: Path | str) -> None:
    json_path = Path(json_path)
    safe_mkdir(json_path.parent)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def sanitize_filename_component(text: str, default: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or default


def make_run_id(prefix: str = "run") -> str:
    safe_prefix = sanitize_filename_component(prefix, "run")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{safe_prefix}_{stamp}"


def append_log_line(log_path: Path | str, message: str) -> None:
    log_path = Path(log_path)
    safe_mkdir(log_path.parent)
    ts = datetime.now().isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def _read_float(path: str) -> Optional[float]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return float(f.read().strip())
    except (OSError, ValueError):
        return None


def _nan() -> float:
    return float("nan")


class RAPLReader:
    """Reads cumulative energy from Intel RAPL sysfs counters.

    Values returned by read_cumulative_joules() are cumulative Joules since reset().
    Missing domains are returned as NaN.
    """

    def __init__(self) -> None:
        self.energy_paths: Dict[str, str] = {}
        self.max_range_uj: Dict[str, Optional[float]] = {}
        self.last_raw_uj: Dict[str, Optional[float]] = {}
        self.cumulative_j: Dict[str, float] = {}

        for domain, energy_path in RAPL_DOMAIN_PATHS.items():
            if os.path.isfile(energy_path) and os.access(energy_path, os.R_OK):
                self.energy_paths[domain] = energy_path
                max_path = str(Path(energy_path).with_name("max_energy_range_uj"))
                self.max_range_uj[domain] = _read_float(max_path)
            else:
                self.max_range_uj[domain] = None

        self.reset()

    def reset(self) -> None:
        self.last_raw_uj = {domain: None for domain in RAPL_DOMAINS}
        self.cumulative_j = {domain: 0.0 for domain in RAPL_DOMAINS}

    def available_domains(self) -> List[str]:
        return sorted(self.energy_paths.keys())

    def read_cumulative_joules(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for domain in RAPL_DOMAINS:
            path = self.energy_paths.get(domain)
            if not path:
                out[domain] = _nan()
                continue

            current_uj = _read_float(path)
            if current_uj is None:
                out[domain] = _nan()
                continue

            last_uj = self.last_raw_uj.get(domain)
            if last_uj is None:
                delta_uj = 0.0
            else:
                delta_uj = current_uj - last_uj
                if delta_uj < 0:
                    max_range = self.max_range_uj.get(domain)
                    if max_range and max_range > 0:
                        # Use modular arithmetic to also tolerate rare multi-wrap cases.
                        delta_uj = (current_uj - last_uj) % max_range
                    else:
                        delta_uj = 0.0
                if delta_uj < 0:
                    delta_uj = 0.0

            self.cumulative_j[domain] += delta_uj / 1_000_000.0
            self.last_raw_uj[domain] = current_uj
            out[domain] = self.cumulative_j[domain]
        return out


def _read_cpu_temp_c() -> float:
    try:
        temps = psutil.sensors_temperatures(fahrenheit=False)
    except Exception:
        return _nan()
    if not temps:
        return _nan()

    preferred_keys = ["coretemp", "k10temp", "cpu_thermal", "acpitz"]
    for key in preferred_keys:
        entries = temps.get(key)
        if entries:
            for entry in entries:
                value = getattr(entry, "current", None)
                if value is not None:
                    return float(value)

    for entries in temps.values():
        if not entries:
            continue
        value = getattr(entries[0], "current", None)
        if value is not None:
            return float(value)
    return _nan()


@dataclass
class PowerSampler:
    """Background sampler for RAPL + basic system telemetry."""

    reader: RAPLReader
    sample_interval_ms: int
    run_id: str
    workload: str
    source_id: str = ""
    source_dataset: str = ""
    app_name: str = ""
    task_type: str = ""
    is_video_workload: str | bool = ""
    input_codec: str = ""
    output_codec: str = ""
    resolution: str = ""
    output_mode: str = ""
    ffmpeg_stream_loop: str | int = ""
    run_limit_mode: str = ""
    terminated_early: str | bool = ""

    def __post_init__(self) -> None:
        self.samples: List[dict] = []
        self.phase = "warmup"
        self.status = "running"
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._start_monotonic = 0.0
        self._sample_index = 0

    def start(self) -> None:
        self.reader.reset()
        self.samples = []
        self.status = "running"
        self._sample_index = 0
        self._start_monotonic = time.monotonic()
        self._stop_event.clear()

        # Prime psutil to avoid an initial meaningless reading.
        psutil.cpu_percent(interval=None)

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase

    def stop(self, status: str = "completed") -> None:
        with self._lock:
            self.status = status
            for row in self.samples:
                row["status"] = status
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join()

    def _run_loop(self) -> None:
        interval_s = max(self.sample_interval_ms / 1000.0, 0.01)
        next_tick = time.monotonic()
        last_energy: Optional[Dict[str, float]] = None
        last_time: Optional[float] = None

        while not self._stop_event.is_set():
            now_monotonic = time.monotonic()
            elapsed_s = now_monotonic - self._start_monotonic
            energy = self.reader.read_cumulative_joules()

            if last_time is None:
                delta_energy = {k: _nan() for k in RAPL_DOMAINS}
                power = {k: _nan() for k in RAPL_DOMAINS}
            else:
                dt = max(now_monotonic - last_time, 1e-9)
                delta_energy = {}
                power = {}
                for domain in RAPL_DOMAINS:
                    current = energy.get(domain, _nan())
                    previous = last_energy.get(domain, _nan()) if last_energy else _nan()
                    if math.isnan(current) or math.isnan(previous):
                        delta_energy[domain] = _nan()
                        power[domain] = _nan()
                    else:
                        interval_j = current - previous
                        delta_energy[domain] = interval_j
                        power[domain] = interval_j / dt

            try:
                freq = psutil.cpu_freq()
                cpu_freq_mhz = float(freq.current) if freq and freq.current else _nan()
            except Exception:
                cpu_freq_mhz = _nan()

            try:
                mem_percent = psutil.virtual_memory().percent
            except Exception:
                mem_percent = _nan()

            row = {
                "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_s": round(elapsed_s, 6),
                "sample_index": self._sample_index,
                "run_id": self.run_id,
                "workload": self.workload,
                "source_id": self.source_id,
                "source_dataset": self.source_dataset,
                "phase": self.phase,
                "app_name": self.app_name,
                "task_type": self.task_type,
                "is_video_workload": self.is_video_workload,
                "input_codec": self.input_codec,
                "output_codec": self.output_codec,
                "resolution": self.resolution,
                "output_mode": self.output_mode,
                "ffmpeg_stream_loop": self.ffmpeg_stream_loop,
                "run_limit_mode": self.run_limit_mode,
                "terminated_early": self.terminated_early,
                "energy_pkg_J": energy.get("pkg", _nan()),
                "energy_core_J": energy.get("core", _nan()),
                "energy_uncore_J": energy.get("uncore", _nan()),
                "energy_dram_J": energy.get("dram", _nan()),
                "delta_energy_pkg_J": delta_energy.get("pkg", _nan()),
                "delta_energy_core_J": delta_energy.get("core", _nan()),
                "delta_energy_uncore_J": delta_energy.get("uncore", _nan()),
                "delta_energy_dram_J": delta_energy.get("dram", _nan()),
                "power_pkg_W": power.get("pkg", _nan()),
                "power_core_W": power.get("core", _nan()),
                "power_uncore_W": power.get("uncore", _nan()),
                "power_dram_W": power.get("dram", _nan()),
                "cpu_util_pct": psutil.cpu_percent(interval=None),
                "cpu_freq_MHz": cpu_freq_mhz,
                "cpu_temp_C": _read_cpu_temp_c(),
                "mem_percent": mem_percent,
                "status": self.status,
            }

            with self._lock:
                row["phase"] = self.phase
                row["status"] = self.status
                self.samples.append(row)

            self._sample_index += 1
            last_time = now_monotonic
            last_energy = energy

            next_tick += interval_s
            wait_s = next_tick - time.monotonic()
            if wait_s > 0:
                self._stop_event.wait(wait_s)
            else:
                next_tick = time.monotonic()
