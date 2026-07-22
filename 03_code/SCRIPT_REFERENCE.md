# VideoRAPL runnable-script index

Run commands from `03_code` unless a card says otherwise. This page is intentionally concise; each link opens the one authoritative usage card with purpose, inputs, outputs, configuration, command, editable settings, fixed settings, and limitations.

| Entry point | Platform | Writes normally? | Detailed card |
| --- | --- | --- | --- |
| `validate_release.py` | Windows/Linux | No | [`03_code/README.md`](README.md#validate_releasepy) |
| `run_pipeline.py` | Windows/Linux; delegated stages vary | Depends on stage | [`03_code/README.md`](README.md#run_pipelinepy) |
| `examples/inspect_release.py` | Windows/Linux | No | [`03_code/README.md`](README.md#examplesinspect_releasepy) |
| `tests/test_smoothing.py` | Windows/Linux | No | [`03_code/README.md`](README.md#teststest_smoothingpy) |
| `collection/collect_ffmpeg_batch.py` | Linux RAPL + FFmpeg | Yes | [`collection/README.md`](collection/README.md#collect_ffmpeg_batchpy) |
| `collection/collect_manual_session.py` | Linux RAPL | Yes | [`collection/README.md`](collection/README.md#collect_manual_sessionpy) |
| `processing/audit_collected_traces.py` | Windows/Linux | Yes | [`processing/README.md`](processing/README.md#audit_collected_tracespy) |
| `processing/combine_collected_traces.py` | Windows/Linux | Yes | [`processing/README.md`](processing/README.md#combine_collected_tracespy) |
| `processing/build_combined_tables.py` | Windows/Linux | Yes | [`processing/README.md`](processing/README.md#build_combined_tablespy) |
| `processing/build_window_dataset.py` | Windows/Linux | Yes | [`processing/README.md`](processing/README.md#build_window_datasetpy) |
| `processing/visualize_dataset.py` | Windows/Linux | Yes | [`processing/README.md`](processing/README.md#visualize_datasetpy) |
| `modeling/run_baseline_task_suite.py` | Windows/Linux | Yes | [`modeling/README.md`](modeling/README.md#run_baseline_task_suitepy) |
| `modeling/run_deep_learning_suite.py` | Windows/Linux; backend dependent | Yes | [`modeling/README.md`](modeling/README.md#run_deep_learning_suitepy) |
| `modeling/run_live_prefix_suite.py` | Windows/Linux; backend dependent | Yes | [`modeling/README.md`](modeling/README.md#run_live_prefix_suitepy) |
| `results_pack/build_consolidated_results.py` | Windows/Linux | Yes | [`results_pack/README.md`](results_pack/README.md#build_consolidated_resultspy) |
| `live_app/copy_models.py` | Windows/Linux | Yes | [`live_app/README.md`](live_app/README.md#copy_modelspy) |
| `live_app/app.py` | Linux RAPL + GUI | Yes | [`live_app/README.md`](live_app/README.md#apppy) |

## Shared configuration

Set `VIDEORAPL_DATA_ROOT`, `VIDEORAPL_RESULTS_ROOT`, `VIDEORAPL_MEDIA_ROOT`, and `VIDEORAPL_APP_ROOT` instead of inserting absolute paths into Python. See [`CONFIGURATION.md`](CONFIGURATION.md).

Support modules such as `release_paths.py`, `collection/rapl_utils.py`, `processing/dataset_utils.py`, and the live-app analyzer/collector/ensemble/post-processing modules are imported by the entry points and are documented in their branch README. They are not separate commands.

Use safe command discovery before a run:

```bash
python validate_release.py --help
python run_pipeline.py --help
python collection/collect_ffmpeg_batch.py --help
python processing/audit_collected_traces.py --help
python live_app/copy_models.py --help
```

Some historical heavyweight scripts print a short static help message rather than exposing every constant as a CLI flag. Their cards identify the relevant symbols. Do not start a training script merely to discover settings; inspect its card and `--help` output first.
