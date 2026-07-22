# Processing code

Run commands below from `03_code` and use a separate writable `VIDEORAPL_DATA_ROOT`. Processing has two incompatible schema boundaries:

- `audit_collected_traces.py` and `combine_collected_traces.py` inspect **private collector outputs** containing acquisition-time fields.
- `build_combined_tables.py` and `build_window_dataset.py` consume the sanitized **public schema** using `trace_id` and `elapsed_time_s`.

Do not point private-schema tools at the published traces and do not publish their outputs without the full sanitization/release process.

## `audit_collected_traces.py`

**Purpose:** inventory new private trace CSVs and check schemas, sampling, counters, phases, metadata consistency, and cross-file conditions.

**Platform:** Windows or Linux with the pinned main environment.

**Inputs:** `$VIDEORAPL_DATA_ROOT/raw/{controlled_ffmpeg,manual_sessions}` or another private raw root supplied by `--root`.

**Outputs:** `metadata/dataset_manifest.csv`, `metadata/dataset_audit_report.csv`, `metadata/bad_files.csv`, and `metadata/logs/audit_summary.json` below `--out`.

**Path configuration:** prefer explicit `--root` and `--out`; their defaults derive from `VIDEORAPL_DATA_ROOT`.

```bash
python processing/audit_collected_traces.py \
  --root "$VIDEORAPL_DATA_ROOT/raw" \
  --out "$VIDEORAPL_DATA_ROOT" \
  --branch all \
  --fail-on-error
```

**Safe changes:** select `ffmpeg`, `manual`, or `all`; choose private input/output roots; omit `--fail-on-error` only for exploratory review.

**Keep fixed for comparison:** required columns, phase definitions, measurement-consistency rules, and error/warning interpretation.

**Limitation:** passing this audit does not make data public. The generated manifest still describes private files and paths.

## `combine_collected_traces.py`

**Purpose:** combine private, audited collector outputs into historical analysis tables.

**Platform:** Windows or Linux with the pinned main environment.

**Inputs:** private raw traces plus the audit outputs under the configured generated/data root.

**Outputs:** `derived/all_samples.csv`, `derived/ffmpeg_samples.csv`, `derived/manual_samples.csv`, and `derived/run_level_summary.csv`.

**Path configuration:** use `--root` and `--generated`; defaults derive from `VIDEORAPL_DATA_ROOT`.

```bash
python processing/combine_collected_traces.py \
  --root "$VIDEORAPL_DATA_ROOT/raw" \
  --generated "$VIDEORAPL_DATA_ROOT" \
  --branch all \
  --include-warnings false
```

**Safe changes:** branch selection and whether reviewed warning-only files are included.

**Keep fixed for comparison:** audit acceptance, source schemas, label meanings, and row-level measurements.

**Limitation:** this historical combiner does not remove timestamps/private IDs, assign public trace IDs, anonymize batches, or build a releasable manifest.

## `build_combined_tables.py`

**Purpose:** rebuild canonical sample-level tables from sanitized public traces and `trace_manifest.csv`.

**Platform:** Windows or Linux; this stage uses the Python standard library.

**Inputs:** `<data-root>/metadata/trace_manifest.csv` and every release-relative raw CSV referenced by that manifest.

**Outputs:** `<data-root>/derived/{all,ffmpeg,manual}_samples.csv`.

**Path configuration:** supply the writable root with `--data-root`.

```bash
python processing/build_combined_tables.py --data-root "$VIDEORAPL_DATA_ROOT"
```

**Safe changes:** only the writable `--data-root` location.

**Keep fixed for paper comparison:** public column names, trace IDs, manifest paths, branch labels, and row ordering.

**Limitation:** it trusts the supplied public manifest; validate the work tree before and after rebuilding.

## `build_window_dataset.py`

**Purpose:** convert active-phase public samples into overlapping sequence windows, engineered features, and window metadata.

**Platform:** Windows or Linux with NumPy and pandas.

**Inputs:** `$VIDEORAPL_DATA_ROOT/derived/all_samples.csv`.

**Outputs:** `$VIDEORAPL_DATA_ROOT/processed/window_sequences.npz`, `window_channel_names.json`, `window_features.csv`, `window_manifest.csv`, `window_build_summary.json`, and a private path-bearing `window_build_log.txt`.

**Path configuration:** set `VIDEORAPL_DATA_ROOT` before Python starts; this script has no path command-line flag.

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
python processing/build_window_dataset.py
```

**Safe changes for a new experiment:** use another writable data root. Changing `WINDOW_LENGTH_S`, `WINDOW_OVERLAP`, `MODELING_CHANNELS`, preserved metadata, or feature definitions creates a new processed interface.

**Keep fixed for paper comparison:** 5-second/50-sample windows, stride 25, seven channels, 83 features, active-phase filtering, public identifiers, and ordering.

**Limitations:** the operational log can contain local paths and must remain private. A modified window interface requires new splits, results, manifests, documentation, and checksums.

## `visualize_dataset.py`

**Purpose:** create exploratory overview, controlled, manual, distribution, diagnostic, and per-workload figures plus plot-backing CSVs.

**Platform:** Windows or Linux with pandas, Matplotlib, and Seaborn.

**Inputs:** combined samples, run summaries, audit outputs, and manifests under `--generated`.

**Outputs:** figure and backing-table directories derived by `dataset_utils.py` from `VIDEORAPL_RESULTS_ROOT`.

**Path configuration:** set `VIDEORAPL_RESULTS_ROOT` and pass the data/generated root with `--generated`.

```bash
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
python processing/visualize_dataset.py \
  --generated "$VIDEORAPL_DATA_ROOT" \
  --sections overview distributions diagnostics
```

**Safe changes:** select plot sections and use separate data/results roots.

**Keep fixed for paper comparison:** source tables, grouping definitions, labels, and any values quoted in captions or prose.

**Limitation:** figures are descriptive; they do not establish classifier validity or causality.

## `dataset_utils.py`

**Role:** imported path, dependency, CSV, JSON, logging, and figure helpers shared by processing scripts. It is not a command-line entry point.

## Recommended public rebuild order

Copy `raw`, `metadata/trace_manifest.csv`, and `splits` into an isolated work data root, then run:

```bash
python processing/build_combined_tables.py --data-root "$VIDEORAPL_DATA_ROOT"
python processing/build_window_dataset.py
```

The canonical public splits remain authoritative. See [`../WORKFLOWS.md`](../WORKFLOWS.md) for work-tree setup and verification commands.
