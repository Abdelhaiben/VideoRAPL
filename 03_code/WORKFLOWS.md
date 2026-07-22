# VideoRAPL code workflows

Commands below assume the current directory is `03_code`. Read [CONFIGURATION.md](CONFIGURATION.md) first. Commands marked writable should use separate data, results, or app roots. For the settings and limitations of one command, follow its card from [SCRIPT_REFERENCE.md](SCRIPT_REFERENCE.md).

## 1. Inspect the release without training

These commands do not intentionally modify the release:

```bash
export PYTHONDONTWRITEBYTECODE=1
python validate_release.py --release-root .. --privacy
python examples/inspect_release.py --release-root .. --task task_workload_all
python run_pipeline.py --stage all --dry-run
python tests/test_smoothing.py
```

Expected headline values are 589 traces, 1,142,410 rows, 40,163 windows, 83 engineered features, and sequence shape `(40163, 50, 7)` with `float32` values.

## 2. Rebuild combined tables and windows safely

Create a working data root and copy the required inputs from the release. Do not point these stages at the verified release if you want to preserve distributed files and hashes.

Required work-tree inputs:

```text
work/01_data/
├── raw/
│   ├── controlled_ffmpeg/
│   └── manual_sessions/
├── metadata/
│   └── trace_manifest.csv
└── splits/
```

Linux example:

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
mkdir -p "$VIDEORAPL_DATA_ROOT"/{raw,metadata,splits,derived,processed}
cp -a ../01_data/raw/. "$VIDEORAPL_DATA_ROOT/raw/"
cp ../01_data/metadata/trace_manifest.csv "$VIDEORAPL_DATA_ROOT/metadata/"
cp -a ../01_data/splits/. "$VIDEORAPL_DATA_ROOT/splits/"

python processing/build_combined_tables.py --data-root "$VIDEORAPL_DATA_ROOT"
python processing/build_window_dataset.py
```

Outputs:

```text
work/01_data/derived/
├── all_samples.csv
├── ffmpeg_samples.csv
└── manual_samples.csv

work/01_data/processed/
├── window_sequences.npz
├── window_channel_names.json
├── window_features.csv
├── window_manifest.csv
├── window_build_summary.json
└── window_build_log.txt
```

The operational build log contains local paths and belongs only in the private work directory. It is not a public release artifact.

Verify the rerun:

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np
import os

root = Path(os.environ["VIDEORAPL_DATA_ROOT"])
summary = json.loads((root / "processed/window_build_summary.json").read_text())
with np.load(root / "processed/window_sequences.npz", allow_pickle=False) as archive:
    print("shape:", archive["X"].shape)
    print("dtype:", archive["X"].dtype)
print("rows:", summary["input_row_count"])
print("windows:", summary["total_number_of_windows"])
print("too short:", summary["number_of_files_skipped_because_too_short"])
PY
```

## 3. Audit newly collected private traces

This workflow applies to new acquisition outputs, not the already-public raw traces.

```bash
python processing/audit_collected_traces.py \
  --root "$VIDEORAPL_DATA_ROOT/raw" \
  --out "$VIDEORAPL_DATA_ROOT" \
  --branch all \
  --fail-on-error
```

Review every error and warning before combining:

```bash
python processing/combine_collected_traces.py \
  --root "$VIDEORAPL_DATA_ROOT/raw" \
  --generated "$VIDEORAPL_DATA_ROOT" \
  --branch all \
  --include-warnings false
```

These historical audit/combine scripts do not perform the complete publication transformation. Before redistribution, a release builder must remove exact timestamps and private IDs, assign stable public trace IDs, normalize labels/paths, regenerate manifests, perform privacy inspection, and create new hashes.

## 4. Collect controlled FFmpeg traces

Platform requirements: Linux, readable Intel RAPL powercap domains, FFmpeg in `PATH`, the main Python environment, sufficient disk space, and locally obtained source media arranged as described in [CONFIGURATION.md](CONFIGURATION.md).

Choose one media mode before running:

- For replication of the original protocol, retain the packaged Xiph/UVG `SOURCE_VIDEOS` catalog and documented files.
- For a new experiment, use any legally obtained video, replace/add/remove `SOURCE_VIDEOS` entries, and create only the derivatives required by the selected decode/transcode tasks. The original source clips are not required.

The complete catalog fields, Y4M/container and raw-YUV examples, master/derivative layout, and filename rules are in [`collection/README.md`](collection/README.md). Different media are scientifically valid for a new experiment but are not an exact reproduction of the published measurements.

Use a private work root:

```bash
export VIDEORAPL_DATA_ROOT=/path/to/private-collection/01_data
export VIDEORAPL_MEDIA_ROOT=/path/to/videorapl-media
python collection/collect_ffmpeg_batch.py
```

The script is interactive. It asks for:

1. batch mode: one task, one family on one source, or one family across multiple sources;
2. source asset(s);
3. decode, encode, or transcode experiment family;
4. full-run or fixed-runtime mode;
5. repetitions, optional duration override, stream looping, cooldown, and notes;
6. final confirmation before collection.

Outputs are written beneath:

```text
$VIDEORAPL_DATA_ROOT/raw/controlled_ffmpeg/
$VIDEORAPL_DATA_ROOT/metadata/collection_logs/controlled_ffmpeg/
```

Interrupting a run saves partial data and records its status. Do not silently delete partial or terminated-early traces; audit and classify them according to the scientific use case.

## 5. Collect manual-session traces

Start the target application/workload yourself and use a private work root:

```bash
export VIDEORAPL_DATA_ROOT=/path/to/private-collection/01_data
python collection/collect_manual_session.py
```

The interactive prompts capture workload metadata, session index, active duration, and notes. After reviewing the printed plan, press Enter to start. The script records warmup, active, and cooldown phases.

Private outputs are written beneath:

```text
$VIDEORAPL_DATA_ROOT/raw/manual_sessions/
$VIDEORAPL_DATA_ROOT/metadata/collection_logs/manual_sessions/
```

Operator behavior, selected content, application version, playback quality, VPN state, and any buffering or interruption must be recorded in private protocol notes. A label such as `youtube_video` describes the intended condition; it is not proof that the requested network resolution was delivered.

## 6. Run model benchmarks

Full training is expensive and can vary by backend. Use a writable results root and a data root containing the processed inputs and canonical split directory:

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
mkdir -p "$VIDEORAPL_RESULTS_ROOT"
```

Run in dependency order:

```bash
python modeling/run_baseline_task_suite.py
python modeling/run_deep_learning_suite.py
python modeling/run_live_prefix_suite.py
```

Or use the pipeline:

```bash
python run_pipeline.py --stage baseline
python run_pipeline.py --stage deep-learning
python run_pipeline.py --stage live-prefix
```

Inputs:

- baseline: `window_features.csv` and `window_manifest.csv`;
- deep learning: `window_sequences.npz`, `window_manifest.csv`, channel names, and baseline outputs;
- live prefix: the same sequence interface plus deep-learning/baseline outputs.

The scripts preserve trace-disjoint splitting and fixed seed 42, but the distributed `01_data/splits` files remain authoritative. Historical runners may write operational split copies inside the separate work results tree. Before score comparison, verify that the train/validation/test trace IDs match the canonical task assignment. Never split individual windows randomly across train and test.

## 7. Consolidate rerun results

After baseline, deep-learning, and live-prefix outputs exist:

```bash
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
python results_pack/build_consolidated_results.py
```

This creates cross-task tables, reports, and figures under:

```text
$VIDEORAPL_RESULTS_ROOT/consolidated/
```

It does not retrain models. Consolidated numbers are only as valid as their source split assignments and task definitions.

## 8. Run the live application

The live application is a post-session PyQt demonstration. It requires Linux RAPL access, the extra GUI dependencies, compatible weights, and a writable runtime root. The core archive contains no weights; use the core-plus-artifact overlay or point `VIDEORAPL_RESULTS_ROOT` at an equivalent results tree:

```bash
python -m pip install -r live_app/requirements.txt
export VIDEORAPL_RESULTS_ROOT=/path/to/results-containing-compatible-weights
export VIDEORAPL_APP_ROOT=/path/to/videorapl-live-runtime
python live_app/app.py
```

Collection records measurements only. After **FINISH & ANALYZE**, the app builds overlapping 50-sample windows and applies this hierarchy:

```text
workload prediction
├── youtube_video -> optional YouTube resolution: 1080p | 1440p | 4k
├── vlc_playback  -> optional VLC resolution: 720p | 1080p | 4k
└── every other label -> no attribute stage
```

Resolution inference is per window and occurs before confidence/voting/hysteresis/short-segment post-processing. Requested/recorded YouTube resolution is not proof of delivered stream resolution.

For each task, the loader searches local app models, deep-learning results, baseline results, and compatible five-second live-prefix results in that order. The first model-bearing root supplies the primary models; the loader does not automatically merge models from every later root. If a deliberately assembled local bundle is required, inspect the available artifacts and run from `03_code`:

```bash
python live_app/copy_models.py --verbose
```

Record the generated model manifest for any reported experiment. The app creates local `models`, `sessions`, and log files under `VIDEORAPL_APP_ROOT`; keep them outside the release. It is not a calibrated energy meter, production classifier, validated streaming system, or security control. Public v1.0.0 artifacts do not include the six informal prototype sessions or timestamp-level ground truth.

## 9. Build publication artifacts after a rerun

A scientific rerun is not automatically a publication-ready release. Before publishing new outputs:

- remove caches, bytecode, virtual environments, temporary files, and operational logs;
- preserve only scientifically useful structured metrics;
- remove personal paths, usernames, timestamps, private IDs, and session records;
- rekey trace-specific artifacts to public IDs;
- remove result-side split duplicates and regenerate canonical split references;
- regenerate `RESULTS_INDEX.csv`, release manifests, archive manifests, and ZIP checksums;
- rerun the release validator and archive overlay tests;
- document software/hardware changes and whether results are directly comparable.
