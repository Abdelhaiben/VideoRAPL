#!/usr/bin/env python3
"""Run or inspect the VideoRAPL public analysis workflow."""
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
from release_paths import APP_ROOT, DATA_ROOT, MEDIA_ROOT, RELEASE_ROOT, RESULTS_ROOT

COMMANDS = {
    "validate": [sys.executable, "validate_release.py", "--release-root", str(RELEASE_ROOT)],
    "combine": [sys.executable, "processing/build_combined_tables.py", "--data-root", str(DATA_ROOT)],
    "windows": [sys.executable, "processing/build_window_dataset.py"],
    "baseline": [sys.executable, "modeling/run_baseline_task_suite.py"],
    "deep-learning": [sys.executable, "modeling/run_deep_learning_suite.py"],
    "live-prefix": [sys.executable, "modeling/run_live_prefix_suite.py"],
    "consolidate": [sys.executable, "results_pack/build_consolidated_results.py"],
}
ORDER = list(COMMANDS)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="append", choices=ORDER + ["all"], required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stages = ORDER if "all" in args.stage else args.stage
    env = os.environ.copy()
    env.update({"VIDEORAPL_DATA_ROOT": str(DATA_ROOT), "VIDEORAPL_RESULTS_ROOT": str(RESULTS_ROOT), "VIDEORAPL_MEDIA_ROOT": str(MEDIA_ROOT), "VIDEORAPL_APP_ROOT": str(APP_ROOT), "PYTHONDONTWRITEBYTECODE": "1"})
    for stage in stages:
        command = COMMANDS[stage]
        print(f"[{stage}]", subprocess.list2cmdline(command))
        if not args.dry_run:
            subprocess.run(command, cwd=Path(__file__).resolve().parent, env=env, check=True)
    return 0
if __name__ == "__main__": raise SystemExit(main())
