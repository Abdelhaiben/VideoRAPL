"""Application configuration, runtime paths, and shared constants."""

from __future__ import annotations

import logging
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get("VIDEORAPL_DATA_ROOT", CODE_ROOT / ".." / "01_data")
).expanduser().resolve()
RESULTS_ROOT = Path(
    os.environ.get("VIDEORAPL_RESULTS_ROOT", CODE_ROOT / ".." / "02_results")
).expanduser().resolve()
APP_ROOT_PATH = Path(
    os.environ.get("VIDEORAPL_APP_ROOT", Path(__file__).resolve().parent)
).expanduser().resolve()

THESIS_MODEL_ROOT = str(RESULTS_ROOT)
BASELINE_ROOT = str(RESULTS_ROOT / "baseline")
DL_CORE_ROOT = str(RESULTS_ROOT / "deep_learning")
LIVE_PREFIX_ROOT = str(RESULTS_ROOT / "live_prefix")
APP_ROOT = str(APP_ROOT_PATH)
LOCAL_MODELS_DIR = str(APP_ROOT_PATH / "models")
SESSION_OUTPUT_DIR = str(APP_ROOT_PATH / "sessions")

WINDOW_SIZE_SAMPLES = 50
STRIDE_SAMPLES = 25
SAMPLING_INTERVAL_S = 0.1
MIN_COLLECTION_DURATION_S = 15
CONFIDENCE_THRESHOLD = 0.55
VOTING_WINDOW_SIZE = 5
VOTING_MIN_AGREE = 4
SWITCH_CONFIRMATION_WINDOWS = 1
MIN_SEGMENT_DURATION_SECONDS = 15
MERGE_SHORT_SEGMENTS = True
RANDOM_SEED = 42
DEFAULT_INCLUDE_POWER_ONLY_MODELS = False

# Backward-compatible aliases for older modules and notebooks that import the
# original constant names. New code should use the explicit names above.
MIN_SEGMENT_DURATION_S = MIN_SEGMENT_DURATION_SECONDS
SMOOTHING_WINDOW = VOTING_WINDOW_SIZE
SMOOTHING_MIN_AGREE = VOTING_MIN_AGREE

APP_TITLE = "RAPL Monitor App"
GUI_TICK_INTERVAL_S = 1.0
MIN_ANALYSIS_WINDOWS = 3
RAPL_WRAP_MARGIN_UJ = 1_000_000.0
SESSION_FILENAME_FORMAT = "%Y%m%d_%H%M%S"

FEATURE_CHANNELS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
]

RAW_COLUMNS = [
    "timestamp",
    "pkg_uj",
    "core_uj",
    "uncore_uj",
    "dram_uj",
    "cpu_util_pct",
    "cpu_freq_MHz",
    "cpu_temp_C",
]

POWER_COLUMNS = [
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
]

RESULTS_CSV_COLUMNS = [
    "elapsed_s",
    "predicted_label",
    "display_label",
    "confidence",
    "power_pkg_W",
    "power_core_W",
    "power_uncore_W",
    "power_dram_W",
]

WORKLOAD_CLASSES = [
    "ffmpeg_decode",
    "ffmpeg_encode",
    "ffmpeg_transcode",
    "vlc_playback",
    "youtube_video",
    "twitch_stream",
    "tiktok_video",
    "browser",
    "idle",
    "vpn_on",
]

RESOLUTION_CLASSES = ["720p", "1080p", "1440p", "4k"]

LABEL_COLORS = {
    "ffmpeg_decode": "#E74C3C",
    "ffmpeg_encode": "#C0392B",
    "ffmpeg_transcode": "#E67E22",
    "vlc_playback": "#F39C12",
    "youtube_video": "#27AE60",
    "twitch_stream": "#8E44AD",
    "tiktok_video": "#16A085",
    "browser": "#2980B9",
    "idle": "#95A5A6",
    "vpn_on": "#7F8C8D",
    "uncertain": "#BDC3C7",
}

RAPL_DOMAIN_PATHS = {
    "package": "/sys/class/powercap/intel-rapl:0/energy_uj",
    "core": "/sys/class/powercap/intel-rapl:0:0/energy_uj",
    "uncore": "/sys/class/powercap/intel-rapl:0:1/energy_uj",
    "dram": "/sys/class/powercap/intel-rapl:0:2/energy_uj",
}


THESIS_MODEL_ROOT_PATH = RESULTS_ROOT
BASELINE_ROOT_PATH = RESULTS_ROOT / "baseline"
DL_CORE_ROOT_PATH = RESULTS_ROOT / "deep_learning"
LIVE_PREFIX_ROOT_PATH = RESULTS_ROOT / "live_prefix"
LOCAL_MODELS_DIR_PATH = APP_ROOT_PATH / "models"
SESSION_OUTPUT_DIR_PATH = APP_ROOT_PATH / "sessions"
LOG_FILE_PATH = SESSION_OUTPUT_DIR_PATH / "rapl_monitor.log"


def ensure_runtime_directories() -> None:
    """Create the runtime directories used by the application."""

    LOCAL_MODELS_DIR_PATH.mkdir(parents=True, exist_ok=True)
    SESSION_OUTPUT_DIR_PATH.mkdir(parents=True, exist_ok=True)


def setup_logging(log_level: int = logging.INFO) -> None:
    """Configure file and console logging for the application."""

    ensure_runtime_directories()

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler_exists = any(
        isinstance(handler, logging.FileHandler)
        and Path(getattr(handler, "baseFilename", "")) == LOG_FILE_PATH
        for handler in root_logger.handlers
    )
    if not file_handler_exists:
        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    stream_handler_exists = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root_logger.handlers
    )
    if not stream_handler_exists:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)
