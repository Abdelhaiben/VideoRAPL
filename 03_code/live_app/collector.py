"""Background collection thread for low-overhead RAPL and CPU sampling."""

from __future__ import annotations

import logging
import threading
import time

from PyQt5.QtCore import QThread, pyqtSignal

from config import GUI_TICK_INTERVAL_S, RAPL_DOMAIN_PATHS, SAMPLING_INTERVAL_S
from utils import (
    RAPLAccessError,
    RAPLNotAvailableError,
    RAPLPermissionDeniedError,
    read_cpu_freq_mhz,
    read_cpu_temp_celsius,
    read_rapl_energy_checked,
)

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:  # pragma: no cover - handled gracefully at runtime.
    psutil = None


class CollectorThread(QThread):
    """Collect raw sysfs and psutil samples with minimal per-tick overhead."""

    tick = pyqtSignal(float, int)
    error = pyqtSignal(str)

    def __init__(self, parent: object | None = None) -> None:
        super().__init__(parent)
        self._collecting = False
        self._raw_rows: list[dict] = []
        self._lock = threading.Lock()
        self._start_perf: float | None = None
        self._last_elapsed_s = 0.0

    def start_collection(self) -> None:
        """Reset internal state and start the collection thread."""

        if self.isRunning():
            return

        with self._lock:
            self._raw_rows = []
        self._collecting = True
        self._last_elapsed_s = 0.0
        self.start()

    def stop_collection(self) -> None:
        """Signal the collection loop to stop."""

        self._collecting = False

    def get_raw_data(self) -> list[dict]:
        """Return a copy of the collected raw sample rows."""

        with self._lock:
            return [dict(row) for row in self._raw_rows]

    def get_elapsed_seconds(self) -> float:
        """Return the current or final collection duration."""

        if self._collecting and self._start_perf is not None:
            return max(time.perf_counter() - self._start_perf, 0.0)
        return max(self._last_elapsed_s, 0.0)

    def is_collecting(self) -> bool:
        """Return whether sampling is currently active."""

        return self._collecting and self.isRunning()

    def _read_cpu_utilization(self) -> float:
        """Read CPU utilization without blocking the sampling loop."""

        if psutil is None:
            return 0.0

        try:
            return float(psutil.cpu_percent(interval=None))
        except Exception as exc:  # pragma: no cover - depends on psutil/platform state.
            logger.debug("Unable to read CPU utilization: %s", exc)
            return 0.0

    def _emit_rapl_error(self, exc: Exception) -> None:
        """Convert a RAPL access exception into a user-facing error message."""

        if isinstance(exc, RAPLPermissionDeniedError):
            message = "Please run with sudo: sudo python app.py"
        elif isinstance(exc, RAPLNotAvailableError):
            message = "RAPL not available on this system"
        else:
            message = str(exc)

        logger.error("Collector stopping because of RAPL access error: %s", message)
        self.error.emit(message)

    def _validate_rapl_access(self) -> None:
        """Verify that all expected RAPL domains can be read before sampling."""

        for domain_name, domain_path in RAPL_DOMAIN_PATHS.items():
            value = read_rapl_energy_checked(domain_path)
            logger.debug("Validated RAPL domain %s with initial value %.3f", domain_name, value)

    def run(self) -> None:
        """Sample raw RAPL and CPU counters on a fixed 100 ms cadence."""

        self._start_perf = time.perf_counter()
        self._last_elapsed_s = 0.0
        next_sample_time = self._start_perf
        last_tick_bucket = -1

        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception as exc:  # pragma: no cover - depends on psutil/platform state.
                logger.debug("Unable to prime psutil.cpu_percent: %s", exc)

        try:
            self._validate_rapl_access()
        except RAPLAccessError as exc:
            self._collecting = False
            self._emit_rapl_error(exc)
            return

        try:
            while self._collecting:
                sample_perf = time.perf_counter()
                elapsed_s = sample_perf - self._start_perf
                wall_clock_timestamp = time.time()

                try:
                    pkg_uj = read_rapl_energy_checked(RAPL_DOMAIN_PATHS["package"])
                    core_uj = read_rapl_energy_checked(RAPL_DOMAIN_PATHS["core"])
                    uncore_uj = read_rapl_energy_checked(RAPL_DOMAIN_PATHS["uncore"])
                    dram_uj = read_rapl_energy_checked(RAPL_DOMAIN_PATHS["dram"])
                except RAPLAccessError as exc:
                    self._collecting = False
                    self._emit_rapl_error(exc)
                    break

                sample_row = {
                    "timestamp": wall_clock_timestamp,
                    "pkg_uj": pkg_uj,
                    "core_uj": core_uj,
                    "uncore_uj": uncore_uj,
                    "dram_uj": dram_uj,
                    "cpu_util_pct": self._read_cpu_utilization(),
                    "cpu_freq_MHz": read_cpu_freq_mhz(),
                    "cpu_temp_C": read_cpu_temp_celsius(),
                }

                with self._lock:
                    self._raw_rows.append(sample_row)
                    sample_count = len(self._raw_rows)

                self._last_elapsed_s = elapsed_s
                tick_bucket = int(elapsed_s // GUI_TICK_INTERVAL_S)
                if elapsed_s >= GUI_TICK_INTERVAL_S and tick_bucket != last_tick_bucket:
                    last_tick_bucket = tick_bucket
                    self.tick.emit(elapsed_s, sample_count)

                next_sample_time += SAMPLING_INTERVAL_S
                sleep_for = next_sample_time - time.perf_counter()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                else:
                    next_sample_time = time.perf_counter()
        finally:
            self._collecting = False
            self._last_elapsed_s = max(self._last_elapsed_s, time.perf_counter() - self._start_perf)
            with self._lock:
                final_count = len(self._raw_rows)
            self.tick.emit(self._last_elapsed_s, final_count)
