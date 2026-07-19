# VideoRAPL code guide

This directory contains the scripts used to collect, validate, process, model, and summarize VideoRAPL data. Start with the non-writing inspection commands below. Collection and full model training are optional and require additional hardware, media, time, and disk space.

## Read this first

- [CONFIGURATION.md](CONFIGURATION.md) explains every configurable root, the required source-media layout, Linux RAPL access, and which constants may be edited.
- [WORKFLOWS.md](WORKFLOWS.md) gives complete commands for inspection, preprocessing, model reruns, result consolidation, and the live application.
- [SCRIPT_REFERENCE.md](SCRIPT_REFERENCE.md) lists each entry point with its input, output, platform, and write behavior.
- The scientific protocol and public/private schema boundary are described in [`../04_docs/COLLECTION_PROTOCOL.md`](../04_docs/COLLECTION_PROTOCOL.md), [`../04_docs/PREPROCESSING_AND_SPLITS.md`](../04_docs/PREPROCESSING_AND_SPLITS.md), and [`../04_docs/REPRODUCIBILITY.md`](../04_docs/REPRODUCIBILITY.md).

## Important safety rule

Treat the extracted release as a verified reference. Validation and inspection are read-only, but collection, preprocessing, training, consolidation, and the live application write files. For writable stages, set `VIDEORAPL_DATA_ROOT`, `VIDEORAPL_RESULTS_ROOT`, or `VIDEORAPL_APP_ROOT` to a separate working directory. Do not train directly into the distributed `02_results` tree or overwrite the published `01_data/processed` products.

The collection scripts produce private collection-time CSV/JSON/log records. They retain wall-clock timestamps, local media paths, and private run identifiers because those fields are useful during acquisition. These outputs are not publication-ready. The public release boundary removes those values, creates stable `VR_FF_######` or `VR_MAN_######` IDs, and changes time to `elapsed_time_s`.

## Environment

From `03_code`, create an isolated environment and install the unchanged paper-pinned requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PowerShell activation:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The optional live application has additional dependencies:

```bash
python -m pip install -r live_app/requirements.txt
```

Do not regenerate either requirements file. The main file is the environment pinned for the paper and has SHA-256 `420B5EA561271A6EE56BEAAA94AC1503D48E28EEAD5C840D69B788916D86D278`.

## Default paths

When the release is extracted normally, no path editing is required:

| Interface | Default | Purpose |
| --- | --- | --- |
| `VIDEORAPL_DATA_ROOT` | `../01_data` | Raw traces, metadata, splits, derived tables, and processed windows |
| `VIDEORAPL_RESULTS_ROOT` | `../02_results` | Baseline, deep-learning, live-prefix, consolidated, and figure outputs |
| `VIDEORAPL_MEDIA_ROOT` | `$VIDEORAPL_DATA_ROOT/source_media` | Non-distributed source videos used only for new FFmpeg collection |
| `VIDEORAPL_APP_ROOT` | `live_app` | Writable live-app models, logs, and sessions |

Use environment variables instead of editing absolute paths into Python files. See [CONFIGURATION.md](CONFIGURATION.md) for Linux and PowerShell examples.

## Fast, read-only checks

Run these from `03_code`:

```bash
python validate_release.py --release-root .. --privacy
python examples/inspect_release.py --release-root ..
python run_pipeline.py --stage all --dry-run
python tests/test_smoothing.py
```

The quick inspection loads `window_sequences.npz` with `allow_pickle=False`, joins windows to a canonical split, and performs no training.

## Pipeline stages

`run_pipeline.py` exposes these stages:

| Stage | Action | Writes? |
| --- | --- | --- |
| `validate` | Validate the release | No |
| `combine` | Rebuild canonical combined sample tables | Yes, under `DATA_ROOT/derived` |
| `windows` | Rebuild 50-sample, stride-25 windows | Yes, under `DATA_ROOT/processed` |
| `baseline` | Run classical ML benchmarks | Yes, under `RESULTS_ROOT/baseline` |
| `deep-learning` | Run sequence models | Yes, under `RESULTS_ROOT/deep_learning` |
| `live-prefix` | Evaluate short observation prefixes | Yes, under `RESULTS_ROOT/live_prefix` |
| `consolidate` | Build cross-task tables and figures | Yes, under `RESULTS_ROOT/consolidated` |
| `all` | Run all stages in order | Yes unless `--dry-run` is supplied |

Preview commands without executing them:

```bash
python run_pipeline.py --stage all --dry-run
```

Run one stage only after configuring writable roots:

```bash
python run_pipeline.py --stage combine
```

## Code branches

| Directory | Purpose |
| --- | --- |
| `collection` | Linux Intel RAPL and FFmpeg/manual-session acquisition |
| `processing` | Private-trace audit plus public combined-table, window, and figure generation |
| `modeling` | Baseline, deep-learning, and live-prefix benchmark implementations |
| `results_pack` | Consolidation of existing structured benchmark outputs |
| `live_app` | Optional Linux RAPL demonstration application |
| `examples` | Safe, non-training release inspection |
| `tests` | Lightweight post-processing assertions |

## Reproducibility limits

The distributed results and canonical assignments remain the reference evidence. Full model reruns can vary across CPU/GPU backends despite fixed seeds. The historical model scripts can materialize task-level split copies in a separate working results tree; those copies are operational outputs, not new authorities. Compare them against `01_data/splits/<task_id>` before interpreting rerun metrics. Do not replace the canonical split files or publish random window-level splits.

