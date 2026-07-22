# Live application

The optional PyQt desktop application is a post-session demonstration of the VideoRAPL inference interface. It samples Linux Intel RAPL counters and auxiliary telemetry during collection, then loads models and performs inference only after the user selects **FINISH & ANALYZE**. It is not a continuously inferring collector.

## Implemented prediction hierarchy

For each overlapping 50-sample window, the application:

1. predicts one first-stage workload/platform label;
2. checks whether that label has a compatible attribute bundle;
3. invokes the YouTube-resolution model only for `youtube_video`, or the VLC-resolution model only for `vlc_playback`;
4. keeps only the workload prediction for every other label;
5. smooths the combined workload/display state and then builds timeline segments.

| First-stage result | Optional second stage | Released attribute classes |
| --- | --- | --- |
| `youtube_video` | `task_youtube_resolution` | `1080p`, `1440p`, `4k` requested/recorded conditions |
| `vlc_playback` | `task_vlc_resolution` | `720p`, `1080p`, `4k` recorded conditions |
| Any other workload or `uncertain` | None | Not applicable |

Attribute inference is per window, before post-processing—not once per segment or session. A missing or low-confidence attribute bundle leaves the base workload label unchanged. YouTube classes describe requested/recorded conditions and must not be interpreted as independently verified delivered stream resolution.

The released defaults use a `0.55` confidence threshold, five-window rolling voting with four-window agreement, a 15-second short-segment threshold, and short-segment merging. Switch-hysteresis logic is present, but the released default requires only one confirmation window; rolling voting is therefore the primary multi-window stabilizer.

## Configure and run

```bash
python -m pip install -r requirements.txt
export VIDEORAPL_RESULTS_ROOT=/path/to/results-containing-compatible-weights
export VIDEORAPL_APP_ROOT=/path/to/videorapl-live-runtime
python app.py
```

Run that command from `live_app`, or use `python live_app/app.py` from `03_code`. `VIDEORAPL_APP_ROOT` must be writable. The application creates local `models`, `sessions`, and logs there; keep them outside the release and out of version control.

Linux RAPL access and domain availability are required. Runtime model locations, thresholds, voting behavior, segment duration, sampling settings, labels, and RAPL domains are defined in `config.py`. Changing them changes application behavior and must be documented during evaluation.

## Model availability and search order

The core archive contains the application code but no serialized model weights. Extract the artifact archive over the same release root, or provide compatible results through `VIDEORAPL_RESULTS_ROOT`.

For workload, YouTube-resolution, and VLC-resolution tasks, the loader searches in this order:

1. `$VIDEORAPL_APP_ROOT/models/<task>`;
2. `$VIDEORAPL_RESULTS_ROOT/deep_learning/<task>`;
3. `$VIDEORAPL_RESULTS_ROOT/baseline/<task>`;
4. compatible five-second live-prefix task roots.

The first root containing usable model files supplies that task's primary models; later roots are not automatically merged into the active model set. To intentionally assemble compatible artifacts in the writable local model directory, inspect the sources first and run:

```bash
python live_app/copy_models.py --verbose
```

Run this from `03_code`. The helper may discover deep-learning, baseline, and live-prefix artifacts, so record the resulting model manifest when reporting an evaluation. The release does not include the private session-level model manifest for the informal prototype observations described in the manuscript.

## Script and module cards

### `app.py`

**Purpose:** start the PyQt desktop interface, collect one RAPL session, launch post-session analysis, and display/export the resulting timeline.

**Platform:** Linux desktop with readable Intel RAPL powercap domains and the live-app dependencies.

**Reads:** Linux RAPL domains and compatible model bundles discovered through `VIDEORAPL_APP_ROOT`/`VIDEORAPL_RESULTS_ROOT`.

**Writes:** runtime models, sessions, CSV/JSON summaries, and logs below the writable `VIDEORAPL_APP_ROOT`.

**Path configuration:** set `VIDEORAPL_RESULTS_ROOT` to compatible artifacts and `VIDEORAPL_APP_ROOT` to a separate writable runtime directory.

```bash
export VIDEORAPL_RESULTS_ROOT=/path/to/results-containing-compatible-weights
export VIDEORAPL_APP_ROOT=/path/to/videorapl-live-runtime
python live_app/app.py
```

**Safe changes for a new demonstration:** writable paths and explicitly documented thresholds/settings in `config.py`.

**Keep fixed when comparing behavior:** sampling interval, feature channels/order, window and stride, label mappings, confidence/voting/segment settings, model bundle, and RAPL domain mapping.

**Limitations:** Linux and readable Intel RAPL interfaces are required. Inference begins only after collection ends; this is not validated continuous monitoring.

### `copy_models.py`

**Purpose:** optionally assemble compatible workload, YouTube-resolution, and VLC-resolution artifacts into `$VIDEORAPL_APP_ROOT/models`.

**Platform:** Windows or Linux with access to the released result artifacts; copied models are intended for the Linux application.

**Reads:** deep-learning, baseline, and compatible five-second live-prefix branches below `VIDEORAPL_RESULTS_ROOT`.

**Writes:** copied model/metadata files plus generated model and weight manifests in the writable local model directory.

**Path configuration:** set `VIDEORAPL_RESULTS_ROOT` to the source results tree and `VIDEORAPL_APP_ROOT` to the writable destination runtime.

```bash
python live_app/copy_models.py --verbose
```

**Safe changes:** use `--no-overwrite` to preserve existing local files and select different writable roots through the environment variables.

**Keep fixed when comparing behavior:** source priority, copied model bundle, task label maps, preprocessing metadata, and generated model manifest.

**Limitations:** duplicate filenames are resolved by source priority, and the helper can discover more model families than a particular manuscript narrative names. Review the source and generated manifest before interpreting the ensemble. Never execute model files from an untrusted source.

### Imported support modules

| Module | Role | Run directly? |
| --- | --- | --- |
| `config.py` | Environment-backed paths, labels, channels, RAPL domains, thresholds, and smoothing settings | No |
| `collector.py` | Low-overhead RAPL/CPU sampling without inference | No |
| `analyzer.py` | Power derivation, overlapping windows, hierarchical inference, smoothing, and segment construction | No |
| `ensemble.py` | Model discovery/loading, feature preparation, label alignment, weighted probabilities, and conditional resolution prediction | No |
| `postprocessing/smoothing.py` | Confidence threshold, rolling vote, hysteresis, short-segment merge, and segment building | No |
| `visualizer.py` | Post-session plots and timeline rendering helpers | No |
| `utils.py` | Counter reset/wrap handling, power conversion, and formatting helpers | No |

Do not edit support-module paths to point at personal directories. Use the documented environment variables. Any change to channels, labels, or model preprocessing can make released weights incompatible.

## Test smoothing without starting the app

From `03_code`:

```bash
python tests/test_smoothing.py
```

The application is demonstration-only. It is not a validated energy meter, production monitoring service, calibrated streaming classifier, or security control, and its predictions must not be generalized beyond compatible hardware, collection conditions, tasks, and model artifacts. The six-session narrative in the manuscript is not accompanied by public session records or timestamp-level ground truth.
