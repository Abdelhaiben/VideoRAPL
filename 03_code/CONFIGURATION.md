# VideoRAPL path and runtime configuration

This guide explains what must be configured before running each code branch. In a normal extracted release, analysis paths already resolve relative to `03_code`; only new collection or an isolated writable rerun needs custom paths.

## Configuration precedence

The code reads path environment variables first and otherwise uses release-relative defaults. `release_paths.py` is the central public path inventory, while historical scripts read the same environment variable names directly.

1. Set environment variables for another data, results, media, or app location.
2. Use a script CLI path flag where one is provided.
3. Edit a Python constant only for experimental parameters that have no environment or CLI interface.

Do not insert a personal absolute path into a distributed Python file. Environment variables keep the code portable and keep paths out of saved source files.

## Path interfaces

| Variable | Default from `03_code` | Read/write behavior |
| --- | --- | --- |
| `VIDEORAPL_DATA_ROOT` | `../01_data` | Readers use `raw`, `metadata`, `splits`, `derived`, and `processed`; collection/preprocessing can write here |
| `VIDEORAPL_RESULTS_ROOT` | `../02_results` | Modeling and consolidation write result branches here |
| `VIDEORAPL_MEDIA_ROOT` | `../01_data/source_media` | Read-only source media for controlled FFmpeg collection; media are not distributed |
| `VIDEORAPL_APP_ROOT` | `03_code/live_app` | Live-app local models, sessions, and logs; use a separate writable directory |

The `dataset_branch` labels remain `ffmpeg` and `manual`. Their public directories are `raw/controlled_ffmpeg` and `raw/manual_sessions`.

## Linux example

Run from `03_code`. The following layout protects the extracted reference data and results:

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
export VIDEORAPL_MEDIA_ROOT=/path/to/videorapl-media
export VIDEORAPL_APP_ROOT=/path/to/videorapl-work/live_app_runtime
export PYTHONDONTWRITEBYTECODE=1
```

Create the writable branches before use:

```bash
mkdir -p "$VIDEORAPL_DATA_ROOT"/{raw,metadata,splits,derived,processed}
mkdir -p "$VIDEORAPL_RESULTS_ROOT"
mkdir -p "$VIDEORAPL_APP_ROOT"
```

For a preprocessing rerun, copy `raw`, `metadata/trace_manifest.csv`, and `splits` from the release into the work data root. Do not use symbolic links if a command might replace or remove the linked directory.

## PowerShell example

```powershell
$env:VIDEORAPL_DATA_ROOT = 'D:\videorapl-work\01_data'
$env:VIDEORAPL_RESULTS_ROOT = 'D:\videorapl-work\02_results'
$env:VIDEORAPL_MEDIA_ROOT = 'D:\videorapl-media'
$env:VIDEORAPL_APP_ROOT = 'D:\videorapl-work\live_app_runtime'
$env:PYTHONDONTWRITEBYTECODE = '1'

New-Item -ItemType Directory -Force `
  $env:VIDEORAPL_DATA_ROOT, `
  $env:VIDEORAPL_RESULTS_ROOT, `
  $env:VIDEORAPL_APP_ROOT | Out-Null
```

Collection and the live RAPL sampler require Linux even though public-data inspection and most offline analysis can run on Windows.

## Controlled FFmpeg source media

Source videos are intentionally not redistributed. There are two valid uses:

1. **Protocol replication:** obtain the documented Xiph/UVG assets under their own terms and retain the packaged catalog/layout. Read [`../04_docs/SOURCE_VIDEO_PROVENANCE.md`](../04_docs/SOURCE_VIDEO_PROVENANCE.md).
2. **A new experiment:** use any legally obtained video that FFmpeg can read. The original assets and filenames are not mandatory. Edit the `SOURCE_VIDEOS` dictionary in `collection/collect_ffmpeg_batch.py`, remove unused entries, and document the changed media/protocol.

Both modes use this root structure:

```text
VIDEORAPL_MEDIA_ROOT/
├── masters/
│   ├── 720/
│   ├── 1080/
│   └── 4k/
└── encoded/
    └── <source_id>/
        ├── <source_id>__h264.mp4
        ├── <source_id>__hevc.mp4
        ├── <source_id>__vp9.webm
        └── <source_id>__av1.mkv
```

The resolution folders are organizational; the catalog entry is the code's source of metadata. `<source_id>` must exactly match a `SOURCE_VIDEOS` key. Encode reads the master, decode reads a codec-matched derivative, and transcode reads the H.264 derivative. Only create derivatives for the tasks you will run.

Every catalog entry supplies a stable ID, provenance label, resolution label, master path below `VIDEORAPL_MEDIA_ROOT`, and master format. Headerless YUV also requires width, height, pixel format, and frame rate in `raw_input`. Complete container/Y4M and raw-YUV examples, removal instructions, derivative naming, and per-script behavior are in [`collection/README.md`](collection/README.md).

Do not put personal names, timestamps, or absolute paths in `source_id`. Changing source media, FFmpeg version, codec options, hardware, sampling, or thermals creates a new experiment and must not be described as an exact reproduction of the packaged measurements.

## Linux Intel RAPL prerequisites

Collection and live prediction read `/sys/class/powercap/...`; these are Linux kernel interfaces and must not be replaced with release paths.

Before collection:

```bash
test -d /sys/class/powercap
find /sys/class/powercap -maxdepth 2 -name energy_uj -print
ffmpeg -version
python -c "import psutil; print(psutil.cpu_count())"
```

The user running the collector needs read permission for the relevant `energy_uj`, `max_energy_range_uj`, and domain-name files. Grant access using an administrator-approved udev/group policy. Do not run the entire analysis environment as root merely to bypass permissions.

RAPL availability and domain names vary by CPU and kernel. The packaged experiment used Intel powercap counters; another processor or missing DRAM/uncore domains can change the schema and scientific comparability.

## Collection constants that may be changed

`collection/collect_ffmpeg_batch.py`:

| Constant | Default | Change only when |
| --- | --- | --- |
| `SAMPLING_INTERVAL_MS` | `100` | Designing a new sampling protocol |
| `WARMUP_SECONDS` / `COOLDOWN_SECONDS` | `10` / `10` | Designing a new phase protocol |
| `DEFAULT_DURATION_SECONDS` | `None` | Limiting every run by default |
| `DEFAULT_STREAM_LOOP` | `0` | Changing input looping behavior |
| `WRITE_REAL_OUTPUT` | `False` | Encoded files are scientifically required and disk space is available |
| `SOURCE_VIDEOS` | packaged catalog | Using different local source assets |

`collection/collect_manual_session.py`:

| Constant | Default | Change only when |
| --- | --- | --- |
| `SAMPLING_INTERVAL_MS` | `100` | Designing a new sampling protocol |
| `WARMUP_SECONDS` / `COOLDOWN_SECONDS` | `10` / `10` | Designing a new phase protocol |
| `DEFAULT_ACTIVE_DURATION_SECONDS` | `30` | Changing the prompted default |
| `USE_WORKLOAD_SUBFOLDERS` | `False` | A private working layout needs workload folders |
| `USE_RESOLUTION_SUBFOLDERS` | `False` | A private working layout needs resolution folders |
| `ENABLE_CPU_STRESS` | `False` | Intentionally collecting a stress-control experiment |
| `WORKLOAD_CHOICES` | packaged labels | Adding a new manually operated workload |

Any protocol change must be recorded with hardware, OS/kernel, ambient conditions, FFmpeg/application version, sampling rate, warmup/active/cooldown durations, and operator procedure.

## Processing constants

`processing/build_window_dataset.py` uses 5-second windows at the inferred 10 Hz rate, producing 50 samples per window with 50% overlap and stride 25. `MODELING_CHANNELS`, feature statistics, and metadata columns encode the published 83-feature interface. Do not change them when reproducing the published benchmark. A change creates a new dataset version and requires new manifests, splits, results, documentation, and checksums.

## Modeling constants

The historical runners expose most training settings as module constants rather than command-line flags:

- baseline: 70/15/15 trace-level fractions and random state 42;
- deep learning: maximum 60 epochs, batch size 128, patience 10, learning rate `1e-3`;
- live prefix: published prefix durations and full-seven/attacker-four channel modes.

For exact benchmark comparison, keep those settings unchanged. Use a separate `VIDEORAPL_RESULTS_ROOT`, retain logs in the private work area, and compare generated trace assignments against `01_data/splits/<task_id>` before comparing scores.

## Live-application configuration

Set `VIDEORAPL_RESULTS_ROOT` to a tree containing compatible model artifacts and set `VIDEORAPL_APP_ROOT` to a writable location. The app creates `models`, `sessions`, and a runtime log under the app root; these directories are excluded from the publication package.

Runtime behavior is configured in `live_app/config.py`, including confidence threshold, voting window, segment merging, sampling interval, and RAPL domain paths. These values affect displayed predictions. The live application is demonstration-only, not a validated continuous-monitoring or security product.

## Values that should not be changed

- Do not rewrite `/sys/class/powercap/...` as a data-directory path.
- Do not change stable public trace IDs in packaged data, manifests, splits, or result filenames.
- Do not rename `trace_id` or `elapsed_time_s` back to private compatibility aliases.
- Do not modify the distributed requirements files.
- Do not change canonical split CSVs or their SHA-256 references.
- Do not place source videos, collection timestamps, local paths, live sessions, caches, or new weights into the public code tree.
