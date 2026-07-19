# Collection code

These Linux-only scripts sample Intel RAPL powercap counters during controlled FFmpeg jobs or manually operated applications. Configure a private `VIDEORAPL_DATA_ROOT`; never collect into the verified public release. Controlled collection also requires `VIDEORAPL_MEDIA_ROOT` with the exact master and encoded-derivative layout in [`../CONFIGURATION.md`](../CONFIGURATION.md).

## Prerequisites

- Linux with readable `/sys/class/powercap/.../energy_uj` interfaces;
- FFmpeg in `PATH` for controlled collection;
- the main pinned environment, including `psutil`;
- locally obtained media with appropriate usage rights;
- a documented hardware, OS/kernel, software, thermal, and operator protocol.

## Controlled FFmpeg

```bash
export VIDEORAPL_DATA_ROOT=/path/to/private-collection/01_data
export VIDEORAPL_MEDIA_ROOT=/path/to/videorapl-media
python collect_ffmpeg_batch.py
```

The interactive script selects source assets, decode/encode/transcode families, repetitions, run limits, and cooldowns. It writes private CSV/JSON/log evidence beneath `raw/controlled_ffmpeg` and `metadata/collection_logs/controlled_ffmpeg`.

## Manual sessions

```bash
export VIDEORAPL_DATA_ROOT=/path/to/private-collection/01_data
python collect_manual_session.py
```

Start and control the intended application yourself, answer the workload/session prompts, review the plan, and press Enter to collect warmup, active, and cooldown phases. Outputs go beneath `raw/manual_sessions` and `metadata/collection_logs/manual_sessions`.

## Publication boundary

Collection outputs intentionally contain wall-clock timestamps, private run IDs, and local operational evidence. They must be audited and transformed before publication. Stable public IDs, `elapsed_time_s`, anonymous batches, label normalization, privacy scanning, manifest generation, and checksums are release-building operations—not collector features.

