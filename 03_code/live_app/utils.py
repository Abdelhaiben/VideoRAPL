"""Shared helper functions for RAPL access, CPU stats, and formatting."""

from __future__ import annotations

import logging
from pathlib import Path

from config import RAPL_WRAP_MARGIN_UJ

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:  # pragma: no cover - handled gracefully at runtime.
    psutil = None


class RAPLAccessError(RuntimeError):
    """Base exception raised when RAPL data cannot be read."""


class RAPLPermissionDeniedError(RAPLAccessError):
    """Raised when sysfs RAPL files require elevated privileges."""


class RAPLNotAvailableError(RAPLAccessError):
    """Raised when sysfs RAPL files are missing on the system."""


def read_rapl_energy_checked(domain_path: str | Path) -> float:
    """Read a single RAPL energy counter and raise a precise access error."""

    path = Path(domain_path)
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except PermissionError as exc:
        raise RAPLPermissionDeniedError(f"Permission denied for RAPL path: {path}") from exc
    except FileNotFoundError as exc:
        raise RAPLNotAvailableError(f"RAPL path not found: {path}") from exc
    except OSError as exc:
        raise RAPLAccessError(f"Unable to read RAPL path {path}: {exc}") from exc
    except ValueError as exc:
        raise RAPLAccessError(f"Invalid RAPL counter value in {path}") from exc


def read_rapl_energy_uj(domain_path: str) -> float | None:
    """Read a single RAPL energy counter. Return None on failure."""

    try:
        return read_rapl_energy_checked(domain_path)
    except RAPLAccessError as exc:
        logger.warning("RAPL read failed for %s: %s", domain_path, exc)
        return None


def compute_power_w(current_uj: float, previous_uj: float, elapsed_s: float) -> float:
    """Compute power in watts from two consecutive energy readings."""

    if elapsed_s <= 0:
        return 0.0
    delta_uj = max(current_uj - previous_uj, 0.0)
    return delta_uj / elapsed_s / 1_000_000.0


def detect_counter_reset(current_uj: float, previous_uj: float) -> bool:
    """Detect RAPL counter wrap-around (current < previous by large margin)."""

    return current_uj < previous_uj and (previous_uj - current_uj) > RAPL_WRAP_MARGIN_UJ


def read_cpu_temp_celsius() -> float:
    """Read CPU temperature via psutil.sensors_temperatures(). Return 0.0 if unavailable."""

    if psutil is None or not hasattr(psutil, "sensors_temperatures"):
        return 0.0

    try:
        temperatures = psutil.sensors_temperatures(fahrenheit=False) or {}
    except Exception as exc:  # pragma: no cover - depends on platform support.
        logger.debug("Unable to read CPU temperatures: %s", exc)
        return 0.0

    values: list[float] = []
    for entries in temperatures.values():
        for entry in entries:
            current = getattr(entry, "current", None)
            if current is not None and current > 0:
                values.append(float(current))

    if not values:
        return 0.0
    return max(values)


def read_cpu_freq_mhz() -> float:
    """Read current CPU frequency via psutil.cpu_freq(). Return 0.0 if unavailable."""

    if psutil is None or not hasattr(psutil, "cpu_freq"):
        return 0.0

    try:
        frequency = psutil.cpu_freq()
    except Exception as exc:  # pragma: no cover - depends on platform support.
        logger.debug("Unable to read CPU frequency: %s", exc)
        return 0.0

    if frequency is None:
        return 0.0
    return float(getattr(frequency, "current", 0.0) or 0.0)


def format_duration(seconds: float) -> str:
    """Format seconds as MM:SS string."""

    total_seconds = max(int(seconds), 0)
    minutes, remaining_seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"
