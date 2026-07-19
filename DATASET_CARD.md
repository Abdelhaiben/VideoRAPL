# VideoRAPL Dataset Card

## Intended use

VideoRAPL supports research on workload, codec, task-type, and resolution inference from approximately 10 Hz Intel RAPL and host-telemetry sequences. The unit of raw analysis is one sample row nested inside a trace; train/validation/test assignment is always made at trace level to prevent window leakage.

## Composition

The release contains 472 controlled FFmpeg traces from 11 public source-video groups and 117 manual traces covering VLC, YouTube, Twitch, TikTok, idle, browser, and VPN conditions. There are 1,142,410 rows and 40,163 overlapping 50-sample windows from 580 traces. Nine valid traces are too short for one window. Forty-four fixed-runtime traces are marked `terminated_early`.

## Collection and processing

Collection used an Intel Core i5-8300H laptop running Ubuntu 24.04 LTS. Package, core, uncore, and DRAM energy counters were read through Linux powercap sysfs at a target interval of 100 ms, with CPU utilization, frequency, temperature, and memory utilization recorded alongside. Windows use only the active phase, never cross trace boundaries, and use a 25-sample stride.

## Evidence tiers

- **Strong:** controlled FFmpeg codec, task-type, transcode-target, and resolution tasks under the recorded protocol.
- **Bounded:** all-workload and VLC tasks on this machine and collection setup.
- **Exploratory:** YouTube resolution labels, which are requested/recorded conditions rather than fully controlled delivery states.
- **Demonstration-only:** the video-versus-baseline binary task.

## Limitations and misuse

This is a single-machine dataset and does not establish cross-hardware, cross-OS, or cross-architecture generalization. Intel RAPL processor-domain readings are not whole-system energy, and `uncore` is not a dedicated-GPU measurement. Overlapping windows must never be randomly split independently. `terminated_early` traces must not support energy-to-completion claims. The data must not be presented as user identification or content identification evidence.

## Privacy and media

Public traces use stable IDs. Exact wall-clock timestamps, timestamp-bearing run IDs, personal paths, sessions, and operational logs are excluded. No source videos or third-party user data are distributed.

## Temporal metadata

The public release retains relative sample time and anonymous collection-batch grouping, but no exact date or clock time. Batch metadata supports sensitivity checks; it does not convert the canonical benchmark into a temporal or batch-held-out evaluation.

## Authorship and affiliation

**Abdelhai Benmoussa**<br>
Creator and maintainer of VideoRAPL

VideoRAPL was independently designed, collected, implemented, evaluated, documented, and released by Abdelhai Benmoussa as part of his undergraduate research at Northwestern Polytechnical University. He is the sole creator, dataset author, repository author, and current maintainer of VideoRAPL v1.0. The university is listed only as his academic affiliation and the institution where the undergraduate research was conducted; it is not the creator, owner, developer, producer, publisher, or maintainer of VideoRAPL.

## Release metadata

VideoRAPL v1.0.0 was released on 2026-07-19. The archival record is [10.5281/zenodo.21442095](https://doi.org/10.5281/zenodo.21442095), and the public source and documentation repository is [https://github.com/Abdelhaiben/VideoRAPL](https://github.com/Abdelhaiben/VideoRAPL).
