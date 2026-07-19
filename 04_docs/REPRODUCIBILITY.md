# Reproducibility Guide

Collection and analysis used distinct environments. Collection ran under Ubuntu 24.04 LTS and requires Linux Intel RAPL powercap access. The reported analysis environment used Windows 11, Python 3.14, and PyTorch 2.11+cpu. Install the paper-pinned dependencies from `03_code/requirements.txt`; install `03_code/live_app/requirements.txt` only for the optional web/live interface.

Validate an extracted core archive with `python 03_code/validate_release.py --release-root .`. Inspect planned commands with `python 03_code/run_pipeline.py --stage all --dry-run`. Rebuild combined tables with the `combine` stage, windows with `windows`, and then run baseline, deep-learning, live-prefix, and `consolidate` stages as needed. Configure paths through the four documented `VIDEORAPL_*_ROOT` environment variables.

Detailed code instructions are in `03_code/README.md`, `03_code/CONFIGURATION.md`, `03_code/WORKFLOWS.md`, and `03_code/SCRIPT_REFERENCE.md`. They specify the non-distributed source-media layout, Linux RAPL prerequisites, writable work-root setup, private/public schema boundary, stage inputs and outputs, and settings that must remain fixed for benchmark comparison.

Full model retraining is computationally expensive and can vary with library/platform nondeterminism. The release therefore provides canonical trace assignments, pretrained artifacts, structured metrics, and hashes in addition to runnable scripts.

## Public command names

Use `validate`, `combine`, `windows`, `baseline`, `deep-learning`, `live-prefix`, and `consolidate` with `run_pipeline.py`. Public preprocessing uses `trace_id` and `elapsed_time_s`; private collection scripts retain their collection-time schema until sanitization.
