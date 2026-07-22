# Reproducibility Guide

Collection and analysis used distinct environments. Collection ran under Ubuntu 24.04 LTS and requires Linux Intel RAPL powercap access. The reported analysis environment used Windows 11, Python 3.14, and PyTorch 2.11+cpu. Install the paper-pinned dependencies from `03_code/requirements.txt`; install `03_code/live_app/requirements.txt` only for the optional PyQt post-session interface.

Validate an extracted core archive with `python 03_code/validate_release.py --release-root .`. Inspect planned commands with `python 03_code/run_pipeline.py --stage all --dry-run`. Rebuild combined tables with the `combine` stage, windows with `windows`, and then run baseline, deep-learning, live-prefix, and `consolidate` stages as needed. Configure paths through the four documented `VIDEORAPL_*_ROOT` environment variables.

Detailed code instructions are in `03_code/README.md`, `03_code/CONFIGURATION.md`, `03_code/WORKFLOWS.md`, and `03_code/SCRIPT_REFERENCE.md`. They specify the non-distributed source-media layout, Linux RAPL prerequisites, writable work-root setup, private/public schema boundary, stage inputs and outputs, and settings that must remain fixed for benchmark comparison.

The original Xiph/UVG sources are needed only when attempting to replicate the documented media protocol. New collections may use other legally obtained FFmpeg-readable videos after updating `SOURCE_VIDEOS`; those measurements constitute a new experiment and must report the changed media and environment. The collection branch README provides the exact catalog fields and derivative naming rules.

Full model retraining is computationally expensive and can vary with library/platform nondeterminism. The release therefore provides canonical trace assignments, pretrained artifacts, structured metrics, and hashes in addition to runnable scripts.

## Public command names

Use `validate`, `combine`, `windows`, `baseline`, `deep-learning`, `live-prefix`, and `consolidate` with `run_pipeline.py`. Public preprocessing uses `trace_id` and `elapsed_time_s`; private collection scripts retain their collection-time schema until sanitization.

## Post-session prototype

The live application does not perform inference while collecting. After collection stops, it predicts a workload/platform label for every 50-sample window. Only `youtube_video` and `vlc_playback` can trigger an optional second-stage resolution model. YouTube supports requested/recorded `1080p`, `1440p`, and `4k`; VLC supports recorded `720p`, `1080p`, and `4k`. All other workloads retain only the first-stage prediction. Smoothing and segment construction occur after both prediction stages.

The core archive contains no serialized model weights. For executable inference, overlay the artifact archive or configure an equivalent `VIDEORAPL_RESULTS_ROOT`. The default loader uses the first model-bearing root in this order: writable local app models, deep-learning results, baseline results, then compatible five-second live-prefix results. It does not automatically merge every model family across those roots.

The released code proves the routing and post-processing mechanics, but the public artifacts contain no session-level evidence for the manuscript's six-session, approximately 26-minute, 17-segment narrative or informal resolution observations. Those statements are demonstration-only and cannot be independently reproduced from v1.0.0. This explanation is a post-release documentation clarification and does not alter the archived code, data, results, or checksums.
