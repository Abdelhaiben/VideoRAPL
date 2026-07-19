# Naming Conventions

## Stable identifiers

- Controlled traces: `VR_FF_######`.
- Manual-session traces: `VR_MAN_######`.
- Anonymous controlled batches: `VRB_FF_##`.
- Anonymous manual batches: `VRB_MAN_##`.
- Windows: `<trace_id>_W#####` in the published processed manifest.

## Paths

Public paths use lowercase snake case, forward slashes in manifests, and no spaces. Raw branches are `controlled_ffmpeg` and `manual_sessions`. Manual workload folders match canonical workload labels. Trace-specific result filenames must begin with a public trace ID.

## Tasks and result branches

Task directories use the exact identifiers in `TASK_DEFINITIONS.md`; the transcode task is always `task_ffmpeg_transcode_target`. Full result branches are `baseline`, `deep_learning`, `live_prefix`, `consolidated`, `figures`, and `figure_data`.

## Public schema

`trace_id` is the only public trace key and `elapsed_time_s` is the only public elapsed-time field. `not_applicable` and `unknown` have distinct meanings documented in the data dictionary. Private collection field names may exist only in collection code or the source-to-public transformation table.

## Results index enums

`task_id` is a canonical task, `exploratory_video_vs_baseline`, `multi_task_summary`, or `not_applicable`. Artifact types are model weight, figure, report, metrics, predictions, summary table, configuration, or other structured data. Evidence tiers are strong, bounded, exploratory, demonstration-only, or not applicable.
