# Collection code

These Linux-only scripts collect new private measurements from Intel RAPL powercap counters. They do not create publication-ready files. Always set `VIDEORAPL_DATA_ROOT` to a private writable work area; never collect into the extracted release.

## Choose the collection workflow

### Reproduce the original media protocol

Obtain the documented Xiph and UVG assets under their own terms, retain the packaged `SOURCE_VIDEOS` entries, and use the original master/derivative layout. See [`../../04_docs/SOURCE_VIDEO_PROVENANCE.md`](../../04_docs/SOURCE_VIDEO_PROVENANCE.md). Even with the same media, another machine or software environment is a replication, not an identical measurement.

### Collect a new experiment with your own videos

The collector does **not** require Xiph or UVG media for a new experiment. You may use any legally obtained clip that FFmpeg can read. Put the files below `VIDEORAPL_MEDIA_ROOT`, edit only the `SOURCE_VIDEOS` dictionary in `collect_ffmpeg_batch.py`, and remove catalog entries you will not use. Record the new content, licensing, FFmpeg version, hardware, and protocol in your private experiment notes.

Use a stable, filesystem-safe `source_id`; do not include a personal name, date, timestamp, or absolute path in it. A container or Y4M entry needs:

```python
"my_clip_1080p30": {
    "source_dataset": "local_experiment",
    "resolution": "1080p",
    "master_path": str(MASTER_VIDEO_DIR / "1080" / "my_clip_1080p30.y4m"),
    "master_format": "y4m",
},
```

A headerless raw-YUV entry must also describe how FFmpeg should interpret the bytes:

```python
"my_clip_4k60": {
    "source_dataset": "local_experiment",
    "resolution": "4k",
    "master_path": str(MASTER_VIDEO_DIR / "4k" / "my_clip_4k60.yuv"),
    "master_format": "yuv",
    "raw_input": {
        "width": 3840,
        "height": 2160,
        "pix_fmt": "yuv420p",
        "fps": 60,
    },
},
```

`source_dataset` is a provenance label, not a required public dataset name. `resolution` records the intended source condition. `master_path` must resolve below `VIDEORAPL_MEDIA_ROOT`; container/Y4M files usually need no `raw_input`, while raw YUV requires correct width, height, pixel format, and frame rate.

## Media directory and derivatives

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

- Encode experiments read the catalog's master file.
- Decode experiments read the matching encoded derivative.
- Transcode experiments read the H.264 derivative and target HEVC, VP9, or AV1.
- The filename stem below `encoded/` must exactly match the `SOURCE_VIDEOS` key.
- You only need derivatives for codecs/tasks you intend to run. Remove unused catalog entries rather than leaving entries that point to missing files.
- The released collector consumes derivatives; it does not contain a separate derivative-generation command. Create them with a documented FFmpeg procedure appropriate to the master format, then verify each file with `ffprobe` before collection.

Changing media, resolution, codec settings, duration, looping, FFmpeg version, hardware, or thermal conditions creates a new experiment. Do not compare it as an exact reproduction of the packaged measurements without reporting those differences.

## Prerequisites

- Linux with readable `/sys/class/powercap/.../energy_uj` interfaces;
- FFmpeg and `ffprobe` in `PATH` for controlled collection;
- the pinned Python environment, including `psutil`;
- locally obtained media with appropriate usage rights;
- a documented hardware, OS/kernel, software, thermal, and operator protocol.

## `collect_ffmpeg_batch.py`

**Purpose:** interactively collect controlled decode, encode, or transcode traces for one or more cataloged sources.

**Platform:** Linux with readable Intel RAPL powercap domains and FFmpeg/ffprobe.

**Reads:** Linux RAPL domains; masters below `$VIDEORAPL_MEDIA_ROOT/masters`; derivatives below `$VIDEORAPL_MEDIA_ROOT/encoded` for decode/transcode.

**Writes:** trace CSVs under `$VIDEORAPL_DATA_ROOT/raw/controlled_ffmpeg` and private JSON/log evidence under `$VIDEORAPL_DATA_ROOT/metadata/collection_logs/controlled_ffmpeg`.

**Configure paths:** set `VIDEORAPL_DATA_ROOT` and `VIDEORAPL_MEDIA_ROOT`. Do not hardcode personal paths in the script.

```bash
export VIDEORAPL_DATA_ROOT=/path/to/private-collection/01_data
export VIDEORAPL_MEDIA_ROOT=/path/to/videorapl-media
python collect_ffmpeg_batch.py
```

**Safe changes for a new experiment:** add/remove `SOURCE_VIDEOS` entries; select sources/tasks interactively; change notes, repetitions, runtime override, cooldown, or looping while recording those choices.

**Keep fixed for paper comparison:** `SAMPLING_INTERVAL_MS=100`, warmup/cooldown, published source catalog, task presets, codec options, null-output behavior, and collection environment. `WRITE_REAL_OUTPUT=False` avoids disk-output effects in the published protocol.

**Limitations:** the script is interactive and hardware-specific. Partial or interrupted runs are saved with status evidence; audit them instead of silently deleting them.

## `collect_manual_session.py`

**Purpose:** collect warmup, active, and cooldown phases while an operator runs a real application such as VLC, YouTube, Twitch, TikTok, browser, idle, or VPN-on.

**Platform:** Linux with readable Intel RAPL powercap domains.

**Reads:** Linux RAPL domains and operator-entered workload/session metadata. The script does not launch or control the target application.

**Writes:** trace CSVs under `$VIDEORAPL_DATA_ROOT/raw/manual_sessions` and private JSON/log evidence under `$VIDEORAPL_DATA_ROOT/metadata/collection_logs/manual_sessions`.

**Configure paths:** set `VIDEORAPL_DATA_ROOT`.

```bash
export VIDEORAPL_DATA_ROOT=/path/to/private-collection/01_data
python collect_manual_session.py
```

**Safe changes for a new experiment:** edit `WORKLOAD_CHOICES` when adding a genuinely documented condition; change prompted duration or private folder grouping; add notes describing content, application version, playback quality, buffering, VPN state, and interruptions.

**Keep fixed for paper comparison:** sampling interval, phase durations, original workload meanings, operator protocol, hardware, and application environment.

**Limitations:** requested YouTube quality is not proof of delivered codec, bitrate, or resolution. Manual labels combine workload and application/network context.

## `rapl_utils.py`

**Role:** imported support module for RAPL discovery, counter sampling, wrap/reset handling, safe names, and CSV/JSON/log writing. It is not a command-line entry point.

The `/sys/class/powercap/...` paths are Linux kernel interfaces and must not be replaced with dataset paths. If a machine exposes different domains, document the mapping and resulting schema; missing DRAM or uncore counters change comparability.

## Publication boundary

Collection outputs intentionally retain wall-clock timestamps, private run IDs, and local operational paths. Before redistribution they require audit, stable public IDs, `elapsed_time_s`, anonymous batches, normalized labels/paths, privacy inspection, manifests, and new checksums. Do not publish collector outputs directly.
