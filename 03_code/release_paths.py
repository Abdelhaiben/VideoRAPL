"""Central release-relative path configuration for VideoRAPL scripts."""
from __future__ import annotations
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = CODE_ROOT.parent
DATA_ROOT = Path(os.environ.get("VIDEORAPL_DATA_ROOT", RELEASE_ROOT / "01_data")).expanduser().resolve()
RESULTS_ROOT = Path(os.environ.get("VIDEORAPL_RESULTS_ROOT", RELEASE_ROOT / "02_results")).expanduser().resolve()
MEDIA_ROOT = Path(os.environ.get("VIDEORAPL_MEDIA_ROOT", DATA_ROOT / "source_media")).expanduser().resolve()
APP_ROOT = Path(os.environ.get("VIDEORAPL_APP_ROOT", CODE_ROOT / "live_app")).expanduser().resolve()

RAW_BRANCHES = {"ffmpeg": DATA_ROOT / "raw" / "controlled_ffmpeg", "manual": DATA_ROOT / "raw" / "manual_sessions"}
PROCESSED_ROOT = DATA_ROOT / "processed"
DERIVED_ROOT = DATA_ROOT / "derived"
METADATA_ROOT = DATA_ROOT / "metadata"
RESULT_BRANCHES = {
    "baseline": RESULTS_ROOT / "baseline",
    "deep_learning": RESULTS_ROOT / "deep_learning",
    "live_prefix": RESULTS_ROOT / "live_prefix",
    "consolidated": RESULTS_ROOT / "consolidated",
    "figures": RESULTS_ROOT / "figures",
    "figure_data": RESULTS_ROOT / "figure_data",
}
