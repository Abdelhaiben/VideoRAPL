# VideoRAPL script reference

Run commands from `03_code` unless stated otherwise. “Writes” describes normal execution, not `--help` or `--dry-run`.

## Top-level interfaces

| Script | Platform | Main inputs | Main outputs | Writes |
| --- | --- | --- | --- | --- |
| `validate_release.py` | Windows/Linux | Complete release tree | JSON status on stdout | No |
| `run_pipeline.py` | Windows/Linux; collection/live remain Linux-only | Configured stage inputs | Delegated stage outputs | Depends on stage |
| `release_paths.py` | Windows/Linux | Environment variables | Path objects imported by scripts | No |

Examples:

```bash
python validate_release.py --release-root .. --privacy
python run_pipeline.py --stage all --dry-run
python run_pipeline.py --stage validate
```

## Collection

| Script | Inputs | Outputs | Important configuration |
| --- | --- | --- | --- |
| `collection/rapl_utils.py` | Linux powercap files and sampler metadata | In-memory samples plus CSV/JSON/log helpers | `/sys/class/powercap/...`; imported by collectors |
| `collection/collect_ffmpeg_batch.py` | Master/encoded media, FFmpeg, interactive experiment selections | Private controlled trace CSV/JSON/log files | `VIDEORAPL_DATA_ROOT`, `VIDEORAPL_MEDIA_ROOT`, `SOURCE_VIDEOS`, sampling/phase constants |
| `collection/collect_manual_session.py` | Operator-selected workload and interactive metadata | Private manual trace CSV/JSON/log files | `VIDEORAPL_DATA_ROOT`, workload list, sampling/phase constants |

The collectors retain private collection metadata. Never publish their output directly.

## Processing

| Script | Schema boundary | Inputs | Outputs |
| --- | --- | --- | --- |
| `processing/audit_collected_traces.py` | Private collection | Raw trace directories | Audit tables, manifests, summaries |
| `processing/combine_collected_traces.py` | Private collection | Audited raw traces and audit results | Historical combined CSV and run summaries |
| `processing/build_combined_tables.py` | Public release | Public raw traces and `trace_manifest.csv` | `derived/{all,ffmpeg,manual}_samples.csv` |
| `processing/build_window_dataset.py` | Public release | `derived/all_samples.csv` | NPZ sequences, feature table, window manifest, channel list, summary, private work log |
| `processing/visualize_dataset.py` | Historical/public analysis | Combined tables and summaries | EDA images and plot-backing tables |

Common commands:

```bash
python processing/audit_collected_traces.py --help
python processing/combine_collected_traces.py --help
python processing/build_combined_tables.py --data-root "$VIDEORAPL_DATA_ROOT"
python processing/build_window_dataset.py
python processing/visualize_dataset.py --help
```

`build_window_dataset.py` reads `VIDEORAPL_DATA_ROOT` when the Python process starts. Set the variable before executing the script.

## Modeling

| Script | Inputs | Output branch | Main settings |
| --- | --- | --- | --- |
| `modeling/run_baseline_task_suite.py` | Window feature table and manifest | `baseline` | 70/15/15 trace-level split, seed 42 |
| `modeling/run_deep_learning_suite.py` | Sequence NPZ, manifest, channels, baseline outputs | `deep_learning` | Up to 60 epochs, batch 128, early stopping, seed 42 |
| `modeling/run_live_prefix_suite.py` | Sequence interface plus DL/baseline outputs | `live_prefix` | Published prefix durations and channel modes |

These are full experiment runners, not small examples. Their `--help` output is intentionally lightweight because the paper implementation is mainly configured through environment variables and documented constants.

## Results packaging

| Script | Inputs | Outputs |
| --- | --- | --- |
| `results_pack/build_consolidated_results.py` | Structured baseline, deep-learning, and live-prefix outputs | `RESULTS_ROOT/consolidated` tables, figures, and reports |

The consolidator summarizes existing evidence and does not train models.

## Live application

| Script/module | Role |
| --- | --- |
| `live_app/app.py` | Starts the interactive demonstration |
| `live_app/config.py` | Runtime roots, model paths, smoothing settings, labels, and RAPL domains |
| `live_app/analyzer.py` | Window construction, inference, and prediction handling |
| `live_app/ensemble.py` | Locates compatible task bundles, loads models, aligns labels, and performs weighted inference |
| `live_app/collector.py` | Samples Linux RAPL and auxiliary CPU measurements without running inference |
| `live_app/copy_models.py` | Optionally assembles compatible workload and resolution artifacts in the writable local model directory |
| `live_app/postprocessing/smoothing.py` | Stabilizes window-level predictions into segments |

Run:

```bash
python -m pip install -r live_app/requirements.txt
python live_app/app.py
```

Set `VIDEORAPL_APP_ROOT` to keep generated sessions and logs outside the release.

The application is post-session. `analyzer.py` first predicts a workload for each window, conditionally predicts resolution only for `youtube_video` or `vlc_playback`, and then passes the combined states to `postprocessing/smoothing.py`. The first model-bearing search root supplies a task's primary models; see `live_app/README.md` before interpreting ensemble composition.

## Examples and tests

| Script | Purpose | Writes |
| --- | --- | --- |
| `examples/inspect_release.py` | Count manifests, safely inspect NPZ, and join a canonical task split | No |
| `tests/test_smoothing.py` | Assertion-based smoothing behavior test | No |

```bash
python examples/inspect_release.py --release-root ..
python tests/test_smoothing.py
```
