# VideoRAPL v1.0: Detailed Release Organization Guide

This is the canonical map of the VideoRAPL v1.0 publication release. It explains what every branch contains, which archive supplies it, how identifiers connect files, which commands are read-only or writable, and where researchers should begin.

Release status: **1.0.0 — Released 2026-07-19**. The archival DOI is [10.5281/zenodo.21442095](https://doi.org/10.5281/zenodo.21442095), and the public source and documentation repository is [https://github.com/Abdelhaiben/VideoRAPL](https://github.com/Abdelhaiben/VideoRAPL). Any later metadata or content change requires regenerated manifests, archives, and external ZIP checksums.

The default GitHub branch includes a post-release clarification of the prototype hierarchy already implemented in the archived `v1.0.0` code. The tag, Zenodo archives, manifests, scientific results, and checksums remain unchanged.

## 1. Start here

Use these entry points according to your goal:

| Goal | Start with |
| --- | --- |
| Understand the dataset and intended use | [`../README.md`](../README.md) and [`../DATASET_CARD.md`](../DATASET_CARD.md) |
| Understand every directory and file family | This guide |
| Inspect columns and engineered features | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) |
| Inspect tasks, splits, and evidence tiers | [`TASK_DEFINITIONS.md`](TASK_DEFINITIONS.md), [`PREPROCESSING_AND_SPLITS.md`](PREPROCESSING_AND_SPLITS.md), and [`EVIDENCE_TIERS.md`](EVIDENCE_TIERS.md) |
| Configure and run code | [`../03_code/README.md`](../03_code/README.md), [`../03_code/CONFIGURATION.md`](../03_code/CONFIGURATION.md), and [`../03_code/WORKFLOWS.md`](../03_code/WORKFLOWS.md) |
| Find a result or model artifact | [`../02_results/RESULTS_INDEX.csv`](../02_results/RESULTS_INDEX.csv) and [`RESULTS_GUIDE.md`](RESULTS_GUIDE.md) |
| Validate an extracted release | `python 03_code/validate_release.py --release-root . --privacy` |
| Verify downloaded ZIPs | The external `SHA256SUMS.txt` distributed beside the two archives |

Treat an extracted release as a verified reference. Inspection and validation are read-only. Collection, preprocessing, training, consolidation, and the live application write files and should use separate working roots.

## 2. Two archives, one release tree

VideoRAPL is distributed as two non-overlapping ZIP archives. Both extract into a directory named `VideoRAPL_v1.0`.

| Archive | Purpose | Main contents |
| --- | --- | --- |
| `VideoRAPL_v1.0-core.zip` | Sufficient for inspection, preprocessing, training, and evaluation | Sanitized raw traces, canonical splits, processed windows, compact reference results, code, documentation, licenses, citation metadata, and core hashes |
| `VideoRAPL_v1.0-artifacts.zip` | Optional large reproducibility payload | Full combined tables, complete experiment outputs, figures, backing data, model weights, artifact citation/license notices, and artifact hashes |

The archives contain no conflicting member paths. Extracting both reconstructs the complete tree:

```text
VideoRAPL_v1.0-core.zip       ─┐
                               ├──> VideoRAPL_v1.0/
VideoRAPL_v1.0-artifacts.zip  ─┘
```

The core archive can be used independently. The artifact archive is an overlay and is most useful when inspecting pretrained weights, complete experiment outputs, all figures, or bulk combined tables.

Each archive has a file-level SHA-256 manifest inside the release. ZIP-level SHA-256 values remain outside both archives in `SHA256SUMS.txt`, avoiding self-reference.

## 3. Complete combined directory map

The complete overlay is organized into numbered scientific branches: data, results, code, and documentation.

```text
VideoRAPL_v1.0/
├── README.md
├── DATASET_CARD.md
├── CHANGELOG.md
├── CITATION.cff
├── CITATION-artifacts.cff
├── LICENSE-data.txt
├── LICENSE-code.txt
├── LICENSE-artifacts.txt
├── ARTIFACTS_README.md
├── 01_data/
│   ├── README.md
│   ├── raw/
│   │   ├── controlled_ffmpeg/
│   │   │   └── <number>-<source-group>/<operation-codec>/VR_FF_######.csv
│   │   └── manual_sessions/
│   │       └── <workload>/<condition>/VR_MAN_######.csv
│   ├── splits/
│   │   ├── task_ffmpeg_decode_codec/
│   │   ├── task_ffmpeg_encode_codec/
│   │   ├── task_ffmpeg_resolution/
│   │   ├── task_ffmpeg_task_type/
│   │   ├── task_ffmpeg_transcode_target/
│   │   ├── task_vlc_resolution/
│   │   ├── task_workload_all/
│   │   ├── task_youtube_resolution/
│   │   └── exploratory_video_vs_baseline/
│   ├── processed/
│   │   ├── window_sequences.npz
│   │   ├── window_channel_names.json
│   │   ├── window_features.csv
│   │   ├── window_manifest.csv
│   │   └── window_build_summary.json
│   ├── metadata/
│   │   ├── trace_manifest.csv
│   │   ├── dataset_manifest.csv
│   │   ├── dataset_audit.csv
│   │   ├── collection_batch_summary.csv
│   │   ├── column_schema.csv
│   │   ├── feature_schema.csv
│   │   ├── label_dictionary.csv
│   │   ├── label_aliases.csv
│   │   ├── source_assets.csv
│   │   ├── channel_order.csv
│   │   ├── excluded_from_windowing.csv
│   │   ├── release_manifest.csv
│   │   ├── core_sha256_manifest.csv
│   │   └── summaries/
│   └── derived/
│       ├── README.md
│       ├── all_samples.csv
│       ├── ffmpeg_samples.csv
│       ├── manual_samples.csv
│       └── run_level_summary.csv
├── 02_results/
│   ├── README.md
│   ├── RESULTS_INDEX.csv
│   ├── artifact_sha256_manifest.csv
│   ├── reference/
│   │   ├── tables/
│   │   └── figures/
│   ├── baseline/
│   ├── deep_learning/
│   ├── live_prefix/
│   │   ├── mode_full7/
│   │   ├── mode_attacker4/
│   │   └── shared/
│   ├── consolidated/
│   │   ├── selected_tasks/
│   │   ├── tables/
│   │   └── reports/
│   ├── figures/
│   │   ├── paper/
│   │   ├── eda/
│   │   │   ├── overview/
│   │   │   ├── distributions/
│   │   │   ├── controlled_ffmpeg/
│   │   │   ├── manual_sessions/
│   │   │   └── summary/
│   │   ├── diagnostics/
│   │   └── per_workload/
│   └── figure_data/
│       ├── eda/
│       ├── diagnostics/
│       └── per_workload/
├── 03_code/
│   ├── README.md
│   ├── CONFIGURATION.md
│   ├── WORKFLOWS.md
│   ├── SCRIPT_REFERENCE.md
│   ├── requirements.txt
│   ├── release_paths.py
│   ├── run_pipeline.py
│   ├── validate_release.py
│   ├── collection/
│   ├── processing/
│   ├── modeling/
│   ├── results_pack/
│   ├── live_app/
│   ├── examples/
│   └── tests/
└── 04_docs/
    ├── RELEASE_STRUCTURE.md
    ├── COLLECTION_PROTOCOL.md
    ├── DATA_DICTIONARY.md
    ├── PREPROCESSING_AND_SPLITS.md
    ├── TASK_DEFINITIONS.md
    ├── RESULTS_GUIDE.md
    ├── REPRODUCIBILITY.md
    ├── EVIDENCE_TIERS.md
    ├── PRIVACY_AND_ETHICS.md
    ├── KNOWN_LIMITATIONS.md
    ├── SOURCE_VIDEO_PROVENANCE.md
    ├── NAMING_CONVENTIONS.md
    ├── MANUSCRIPT_ALIGNMENT.md
    └── build_reports/
        ├── BUILD_REPORT_data.md
        ├── BUILD_REPORT_results.md
        ├── BUILD_REPORT_code.md
        └── BUILD_REPORT_release.md
```

`01_data/derived` and the complete experiment/figure branches are supplied by the artifact archive. The complete on-disk publication workspace shown above is the tested core-plus-artifact overlay.

## 4. Branch responsibilities

| Branch | Scientific role | Typical grain | Archive | Normal user action |
| --- | --- | --- | --- | --- |
| `01_data/raw` | Sanitized public measurements | One CSV per trace; one row per sample | Core | Read |
| `01_data/splits` | Authoritative benchmark assignments | One row per trace or window assignment | Core | Read only |
| `01_data/processed` | Model-ready windows and features | One row/tensor item per window | Core | Read; rebuild only in a work tree |
| `01_data/metadata` | Schemas, manifests, audit evidence, summaries, hashes | Trace, label, feature, or file | Core | Read |
| `01_data/derived` | Bulk sample-level combined tables | One row per raw sample | Artifact | Read; regenerate if omitted |
| `02_results/reference` | Compact manuscript-aligned evidence | Table or selected figure | Core | Read |
| Complete `02_results` experiment branches | Full metrics, predictions, reports, and weights | Task/model/split/artifact | Artifact | Read; rerun only in a work tree |
| `03_code` | Collection, processing, modeling, packaging, validation, and examples | Script/module | Core | Read or copy to work environment |
| `04_docs` | Scientific interpretation and release documentation | Document/report | Core | Read |

The verified release tree is not a scratch directory. Writable commands should use environment variables pointing to separate data, results, media, or application roots.

## 5. Root-level publication files

| File | Purpose | Archive |
| --- | --- | --- |
| [`../README.md`](../README.md) | Main entry point, composition, quick start, licensing, and navigation | Core |
| [`../DATASET_CARD.md`](../DATASET_CARD.md) | Intended use, collection context, evidence scope, risks, and limitations | Core |
| [`../CITATION.cff`](../CITATION.cff) | Machine-readable citation metadata for the release | Core |
| [`../CHANGELOG.md`](../CHANGELOG.md) | Version history and release date | Core |
| [`../LICENSE-data.txt`](../LICENSE-data.txt) | CC BY 4.0 for data and documentation | Core |
| [`../LICENSE-code.txt`](../LICENSE-code.txt) | MIT license for `03_code` | Core |
| [`../ARTIFACTS_README.md`](../ARTIFACTS_README.md) | Standalone explanation of the artifact overlay | Artifact |
| [`../CITATION-artifacts.cff`](../CITATION-artifacts.cff) | Citation notice present in the artifact archive | Artifact |
| [`../LICENSE-artifacts.txt`](../LICENSE-artifacts.txt) | CC BY 4.0 for results, figures, and model artifacts | Artifact |

Citation metadata lists Abdelhai Benmoussa as the sole author of VideoRAPL and records DOI [10.5281/zenodo.21442095](https://doi.org/10.5281/zenodo.21442095), release date `2026-07-19`, and repository [https://github.com/Abdelhaiben/VideoRAPL](https://github.com/Abdelhaiben/VideoRAPL). Northwestern Polytechnical University appears only as his academic affiliation and the institution where the undergraduate research was conducted; it is not the creator, owner, developer, producer, publisher, or maintainer. No ORCID is included because none was supplied.

## 6. Data flow and provenance

The public scientific workflow is:

```mermaid
flowchart LR
    A["Sanitized raw traces<br/>01_data/raw"] --> B["Audit, schemas, manifests<br/>01_data/metadata"]
    A --> C["Combined sample tables<br/>01_data/derived"]
    C --> D["50-sample windows<br/>01_data/processed"]
    B --> D
    D --> E["Canonical trace assignments<br/>01_data/splits"]
    E --> F["Baseline and sequence models<br/>02_results"]
    D --> F
    F --> G["Consolidated tables and figures<br/>02_results/consolidated"]
    B --> H["Reference evidence<br/>02_results/reference"]
    G --> H
```

Private acquisition records exist outside the public release. The publication boundary removes exact timestamps, local paths, and private run identifiers, assigns stable public IDs, normalizes labels and paths, and regenerates every manifest and checksum.

## 7. `01_data`: data products and metadata

### 7.1 `raw`: sanitized trace-level measurements

The public raw tier contains exactly **589 CSV traces** and **1,142,410 sample rows**:

| Public directory | Scientific branch | Trace ID format | Traces |
| --- | --- | --- | ---: |
| `raw/controlled_ffmpeg` | Controlled FFmpeg experiments | `VR_FF_######` | 472 |
| `raw/manual_sessions` | Manual/real-world sessions | `VR_MAN_######` | 117 |

Every raw CSV uses the 33-column public schema documented in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). It includes `elapsed_time_s`, measurement channels, phase, workload labels, experimental conditions, and status fields. It contains no exact collection time, private run ID, compatibility `file_id`, or personal path.

#### Controlled FFmpeg hierarchy

`controlled_ffmpeg` contains 11 numbered source groups for Xiph and UVG assets. Each group contains operation/codec directories such as `decode_av1`, `decode_h264`, `decode_hevc`, and `decode_vp9`, plus relevant encode and transcode conditions.

The numeric prefixes provide stable lexical ordering. The underlying source videos are not included; see [`SOURCE_VIDEO_PROVENANCE.md`](SOURCE_VIDEO_PROVENANCE.md).

#### Manual-session hierarchy

`manual_sessions` uses neutral filesystem labels:

- `firefox_open`;
- `idle`;
- `tiktok_stream`;
- `twitch_stream`;
- `vlc_playback`;
- `vpn_on`;
- `youtube_video`.

VLC retains `720`, `1080`, and `4k` condition folders and codec distinctions where recorded. YouTube retains `1080`, `1440`, and `4k` requested/recorded condition folders. These labels must be interpreted according to `resolution_label_basis`; YouTube delivery was not independently verified.

### 7.2 `metadata`: the authoritative indexing layer

[`../01_data/metadata/trace_manifest.csv`](../01_data/metadata/trace_manifest.csv) is the primary trace index. It connects each public trace ID to its release path, branch, workload, anonymous collection batch, within-batch order, resolution-label basis, window eligibility, and other trace-level metadata.

Important metadata files:

| File | Role |
| --- | --- |
| `trace_manifest.csv` | Canonical trace inventory and public metadata |
| `dataset_manifest.csv` | Public dataset path inventory |
| `dataset_audit.csv` | Per-trace validation outcomes |
| `collection_batch_summary.csv` | Counts for six controlled and seven manual anonymous batches |
| `column_schema.csv` | Machine-readable raw-column definitions and source-to-public transformations |
| `feature_schema.csv` | Definitions for all 83 engineered features |
| `label_dictionary.csv` | Canonical labels, definitions, scopes, and evidence tiers |
| `label_aliases.csv` | Accepted normalization aliases |
| `source_assets.csv` | Source-asset provenance metadata without redistributing videos |
| `channel_order.csv` | Sequence-channel ordering |
| `excluded_from_windowing.csv` | The nine valid traces too short to produce a 50-sample window |
| `release_manifest.csv` | File-level path, size, SHA-256, and archive assignment for the complete release |
| `core_sha256_manifest.csv` | File-level SHA-256 manifest for core members |
| `summaries/` | Lightweight branch, workload, codec, resolution, phase, task, and status summaries |

Anonymous batch IDs use `VRB_FF_01` through `VRB_FF_06` and `VRB_MAN_01` through `VRB_MAN_07`. They allow batch-effect analysis without exposing dates or clock times. Canonical benchmark splits are trace-disjoint but are not batch-held-out evaluations.

### 7.3 `processed`: aligned model-ready windows

The processed tier contains **40,163 windows** from **580 traces**. Nine valid traces are too short after active-phase filtering. Counts are 27,268 controlled windows and 12,895 manual windows.

| File | Grain and purpose |
| --- | --- |
| `window_sequences.npz` | Key `X`, shape `(40163, 50, 7)`, dtype `float32`; raw seven-channel windows |
| `window_channel_names.json` | Exact channel order for the tensor |
| `window_features.csv` | One row per window with `window_dataset_index` plus 83 engineered features |
| `window_manifest.csv` | One row per window with trace, label, anonymous-batch, and positional metadata |
| `window_build_summary.json` | Normalized counts, sampling/window parameters, and excluded-trace summary |

Load the NPZ without executing pickle content:

```python
import numpy as np

with np.load("01_data/processed/window_sequences.npz", allow_pickle=False) as archive:
    X = archive["X"]
    print(X.shape, X.dtype)
```

The window length is 50 samples, stride 25, at an inferred sampling interval of approximately 0.1 seconds. Forty-four `terminated_early` traces remain valid for window analysis but are unsuitable for energy-to-completion comparisons.

### 7.4 `splits`: the only authoritative assignments

`01_data/splits` contains eight canonical benchmark tasks and one exploratory task. Each task directory has the same interface:

```text
<task_id>/
├── assignments.csv
├── train_files.csv
├── val_files.csv
├── test_files.csv
├── train_windows.csv
├── val_windows.csv
├── test_windows.csv
└── split_summary.json
```

The assignments are trace-level 70/15/15 splits with random state 42. Train, validation, and test trace IDs do not overlap. Window CSVs expand the trace assignment only after the trace-level split is fixed.

Every `*_files.csv` includes trace metadata such as anonymous batch and resolution-label basis. Every split summary records trace/window counts, per-split anonymous-batch coverage, rare-class limitations, and the warning that the benchmark is not batch-held-out.

Do not create random window-level splits. Windows from one trace are correlated and must remain in one partition.

### 7.5 `derived`: optional bulk sample tables

The artifact archive supplies:

- `all_samples.csv` for all traces;
- `ffmpeg_samples.csv` for the controlled branch;
- `manual_samples.csv` for the manual/real-world branch;
- `run_level_summary.csv` for one-row-per-trace bulk analysis.

Each row carries canonical `trace_id`, release path, dataset branch, and the public sample schema. These large tables are conveniences for bulk analysis. The core archive can regenerate them from raw traces with `processing/build_combined_tables.py`.

## 8. Identifier and join model

The release uses explicit keys rather than filenames inferred from private source data.

```mermaid
flowchart TD
    T["trace_id<br/>VR_FF_###### or VR_MAN_######"] --> R["Raw CSV filename"]
    T --> M["trace_manifest.csv"]
    T --> S["Trace-level split files"]
    T --> W["window_manifest.csv"]
    W --> I["window_dataset_index"]
    I --> F["window_features.csv row"]
    I --> N["window_sequences.npz axis 0"]
    S --> SW["Split window CSVs"]
    T --> P["Trace-specific result paths"]
    P --> X["RESULTS_INDEX.csv"]
    M --> B["collection_batch_id"]
```

### `trace_id`

`trace_id` is the stable public trace key. It appears in raw filenames, trace manifests, window manifests, split files, summaries, and trace-specific result paths. A public trace-specific result filename must begin with `VR_FF_######` or `VR_MAN_######`.

### `collection_batch_id`

This trace-level field reveals anonymous grouping only. `run_order_in_batch` gives positive within-batch order in `trace_manifest.csv`; it is not repeated in sample-level tables. There is no public mapping to calendar dates.

### `window_dataset_index`

This integer aligns three processed products:

1. a row in `window_manifest.csv`;
2. a row in `window_features.csv`;
3. axis zero of array `X` in `window_sequences.npz`.

### Split keys

Trace split files join on `trace_id`. Window split files join on `window_dataset_index` and retain the originating trace ID. The task directory name is the canonical `task_id`.

### Result keys

[`../02_results/RESULTS_INDEX.csv`](../02_results/RESULTS_INDEX.csv) is the discovery interface for 2,781 result artifacts. Each row records artifact path, results branch, task, model family, observation mode, prefix duration, data split, artifact type, metric names, evidence tier, weight status, canonical split reference, SHA-256, and byte size.

## 9. `02_results`: reference and complete evidence

### 9.1 `reference`: compact core evidence

`reference/tables` and `reference/figures` contain selected manuscript-aligned evidence so the core archive remains understandable without the larger artifact overlay. Some lightweight figures intentionally duplicate complete figure-tree content for independent core usability.

### 9.2 Baseline and deep-learning branches

`baseline` and `deep_learning` each contain a `shared` directory and eight canonical task roots. Task roots contain structured metrics, figures, model artifacts, reports, and a `split_reference.json`.

There are no `02_results/**/splits` directories. `01_data/splits` is the sole authority. Each `split_reference.json` records the canonical task, release-relative split directory, policy and seed, trace/window counts, and SHA-256 of every canonical split file.

### 9.3 `live_prefix`

This branch separates observation modes:

- `mode_full7`: all seven measurement channels;
- `mode_attacker4`: restricted four-channel observation mode;
- `shared`: cross-mode summaries.

Each mode includes all eight canonical tasks plus `exploratory_video_vs_baseline`, with task-level split references rather than copied split CSVs.

### 9.4 `consolidated`

This branch assembles existing experiment outputs without retraining:

- `selected_tasks` for task-focused summaries;
- `tables` for cross-task comparisons;
- `reports` for structured interpretation.

The corresponding builder is `03_code/results_pack/build_consolidated_results.py`. Its public output root is `02_results/consolidated`.

### 9.5 `figures` and `figure_data`

`figures` contains only images plus README/catalog Markdown. It is organized into paper figures, EDA, diagnostics, and per-workload figures. The EDA tree separates overview, distributions, controlled FFmpeg, manual sessions, and summary views.

Plot-backing CSV/JSON data live in the parallel `figure_data` branch. This keeps the figure directory human-browsable while preserving machine-readable plotting inputs.

### 9.6 Result integrity files

| File | Purpose |
| --- | --- |
| `RESULTS_INDEX.csv` | Complete hashed discovery index for result artifacts |
| `artifact_sha256_manifest.csv` | File-level SHA-256 manifest for artifact-archive members |
| `split_reference.json` | Task-local pointer and hashes for canonical `01_data/splits` files |

## 10. Task registry and evidence tiers

| Task ID | Target | Scope | Evidence tier |
| --- | --- | --- | --- |
| `task_ffmpeg_decode_codec` | Input codec | Controlled decode | Strong |
| `task_ffmpeg_encode_codec` | Output codec | Controlled encode | Strong |
| `task_ffmpeg_resolution` | Resolution | Controlled FFmpeg | Strong |
| `task_ffmpeg_task_type` | Decode/encode/transcode | Controlled FFmpeg | Strong |
| `task_ffmpeg_transcode_target` | Output codec | H.264 transcode | Strong |
| `task_vlc_resolution` | Recorded resolution | VLC sessions | Bounded |
| `task_workload_all` | Workload | Controlled and manual | Bounded |
| `task_youtube_resolution` | Requested/recorded resolution | YouTube sessions | Exploratory |
| `exploratory_video_vs_baseline` | Video versus baseline | Selected workloads | Demonstration-only |

Controlled evidence is the strongest. VLC and cross-branch workload results are bounded by manual-session conditions. YouTube resolution is exploratory because delivered quality was not independently verified. Binary video-versus-baseline results are demonstrations rather than general security claims.

## 11. `03_code`: public workflow interfaces

### 11.1 Code manuals

| Document | Purpose |
| --- | --- |
| [`../03_code/README.md`](../03_code/README.md) | Code overview, environment, path defaults, safety rules, and quick checks |
| [`../03_code/CONFIGURATION.md`](../03_code/CONFIGURATION.md) | Environment variables, exact non-distributed media layout, Linux RAPL permissions, editable constants, and fixed benchmark settings |
| [`../03_code/WORKFLOWS.md`](../03_code/WORKFLOWS.md) | Step-by-step inspection, preprocessing, collection, training, consolidation, and live-app workflows |
| [`../03_code/SCRIPT_REFERENCE.md`](../03_code/SCRIPT_REFERENCE.md) | Every entry point with platform, inputs, outputs, configuration, and write behavior |

The unchanged paper-pinned environment is in `03_code/requirements.txt`. Its required SHA-256 is:

```text
420B5EA561271A6EE56BEAAA94AC1503D48E28EEAD5C840D69B788916D86D278
```

The live application retains its separate `live_app/requirements.txt` for additional interface dependencies.

### 11.2 Code branches

| Directory | Purpose | Important entry points |
| --- | --- | --- |
| `collection` | Linux Intel RAPL acquisition for FFmpeg and manual sessions | `collect_ffmpeg_batch.py`, `collect_manual_session.py`, `rapl_utils.py` |
| `processing` | Private-trace audit plus public combined-table, window, and figure generation | `audit_collected_traces.py`, `combine_collected_traces.py`, `build_combined_tables.py`, `build_window_dataset.py`, `visualize_dataset.py` |
| `modeling` | Classical, sequence, and short-prefix benchmark suites | `run_baseline_task_suite.py`, `run_deep_learning_suite.py`, `run_live_prefix_suite.py` |
| `results_pack` | Cross-task consolidation without retraining | `build_consolidated_results.py` |
| `live_app` | Optional post-session Linux RAPL demonstration application | `app.py`, `collector.py`, `analyzer.py`, `ensemble.py`, `copy_models.py`, post-processing modules |
| `examples` | Safe non-training inspection | `inspect_release.py` |
| `tests` | Lightweight behavior tests | `test_smoothing.py` |

Begin with [`../03_code/README.md`](../03_code/README.md). It routes users by goal and contains the top-level/example/test usage cards. Each major branch README provides one complete card per runnable script; `CONFIGURATION.md` centralizes paths and editable settings, `WORKFLOWS.md` contains multi-stage procedures, and `SCRIPT_REFERENCE.md` is only the concise index. This avoids a separate manual for every Python file while keeping every entry point independently discoverable.

### 11.3 Portable paths

No personal absolute paths are stored in public Python. Four environment variables control runtime locations:

| Variable | Release-relative default | Role |
| --- | --- | --- |
| `VIDEORAPL_DATA_ROOT` | `../01_data` | Raw, metadata, split, derived, and processed data |
| `VIDEORAPL_RESULTS_ROOT` | `../02_results` | Experiment and consolidated outputs |
| `VIDEORAPL_MEDIA_ROOT` | `DATA_ROOT/source_media` | Non-distributed source media for new controlled collection |
| `VIDEORAPL_APP_ROOT` | Packaged `live_app` directory | Writable application models, sessions, and logs |

For writable work, override these defaults with separate directories. Do not train into the verified distributed result tree or collect private timestamp-bearing records into the public data tree.

### 11.4 Public pipeline stages

The stage sequence is:

```text
validate → combine → windows → baseline → deep-learning → live-prefix → consolidate
```

Preview without executing:

```bash
python 03_code/run_pipeline.py --stage all --dry-run
```

`validate` is read-only. Every later stage writes data or results and should use configured work roots.

### 11.5 Collection boundary and source media

Collection and live RAPL sampling require Linux and readable `/sys/class/powercap/...` interfaces. These kernel paths are hardware interfaces, not data directories, and are intentionally preserved.

Exact protocol replication requires locally obtained Xiph/UVG media below `VIDEORAPL_MEDIA_ROOT`; media are excluded because third-party terms apply. A new experiment may instead use any legally obtained FFmpeg-readable video by updating the released `SOURCE_VIDEOS` catalog and following the same master/derivative interface. The original clips are not mandatory for a new experiment, but changed media must not be described as an exact reproduction. Catalog examples, removal rules, and the master/encoded layout are documented in [`../03_code/collection/README.md`](../03_code/collection/README.md) and [`../03_code/CONFIGURATION.md`](../03_code/CONFIGURATION.md).

Collection scripts emit private CSV/JSON/log records with acquisition-time identifiers, wall-clock evidence, and local operational paths. They document the original protocol but do not produce publication-ready files. Public conversion must remove private fields, assign stable IDs, normalize paths/labels, privacy-scan all content, and regenerate manifests and checksums.

### 11.6 Prototype inference hierarchy

The live application separates collection from inference. `collector.py` samples measurements without loading or invoking models. After collection ends, `analyzer.py` builds 50-sample windows and predicts one workload/platform label per window. It conditionally invokes `task_youtube_resolution` only for `youtube_video` and `task_vlc_resolution` only for `vlc_playback`; all other workload labels retain no second-stage attribute.

YouTube attribute classes are requested/recorded `1080p`, `1440p`, and `4k`. VLC attribute classes are recorded `720p`, `1080p`, and `4k`. These window-level predictions are combined with the workload label before confidence thresholding, rolling voting, switch-hysteresis logic, short-segment merging, and final segment construction.

The core archive supplies code but no serialized weights. The artifact overlay supplies compatible task artifacts. For each task, `ensemble.py` uses the first model-bearing root among local app models, deep-learning results, baseline results, and compatible five-second live-prefix results; later roots are not automatically merged into the primary model set. `copy_models.py` is an optional helper for intentionally assembling a local bundle, whose generated manifest should be retained for any reported rerun.

## 12. `04_docs`: scientific interpretation

| Document | Purpose |
| --- | --- |
| `RELEASE_STRUCTURE.md` | Canonical organization, archive, data-flow, and navigation guide |
| `COLLECTION_PROTOCOL.md` | Hardware/OS separation, RAPL sampling, phases, and workload procedure |
| `DATA_DICTIONARY.md` | 33 raw columns, source-to-public transformations, processed interface, and 83 engineered features |
| `PREPROCESSING_AND_SPLITS.md` | Public schema conversion, windows, trace-level split policy, batch metadata, and counts |
| `TASK_DEFINITIONS.md` | Canonical task targets, scopes, and evidence tiers |
| `RESULTS_GUIDE.md` | Result-tree interpretation, indexes, split references, and artifact selection |
| `REPRODUCIBILITY.md` | Environment separation, validation commands, and retraining limits |
| `EVIDENCE_TIERS.md` | Interpretation rules for strong, bounded, exploratory, and demonstration-only evidence |
| `PRIVACY_AND_ETHICS.md` | Removed information, anonymous batches, ethical scope, and prohibited inference |
| `KNOWN_LIMITATIONS.md` | Hardware, batch, manual-session, source-media, and generalization limitations |
| `SOURCE_VIDEO_PROVENANCE.md` | Xiph/UVG provenance and third-party restrictions |
| `NAMING_CONVENTIONS.md` | Public IDs, task names, POSIX manifest paths, sentinel values, and result-index enums |
| `MANUSCRIPT_ALIGNMENT.md` | Dataset/result claims mapped to packaged evidence and code stages |

### Build reports

`04_docs/build_reports` contains redacted reports for data, results, code, and the complete release. They record counts, exclusions, transformations, sizes, verification outcomes, privacy status, clean preprocessing reproduction, source immutability, and archive acceptance.

## 13. Researcher workflows

### 13.1 Inspect the release safely

From the extracted release root:

```bash
python 03_code/validate_release.py --release-root . --privacy
python 03_code/examples/inspect_release.py --release-root .
```

The example safely loads the NPZ with `allow_pickle=False`, inspects manifests, and joins windows to a canonical split without training.

### 13.2 Explore dataset composition

Begin with `01_data/metadata/summaries`, `trace_manifest.csv`, and `collection_batch_summary.csv`. Use `01_data/derived` only when row-level bulk analysis is needed.

### 13.3 Rebuild preprocessing outputs

Follow [`../03_code/WORKFLOWS.md`](../03_code/WORKFLOWS.md). Copy required raw/metadata/split inputs into a separate work data root, then run:

```bash
python 03_code/processing/build_combined_tables.py --data-root <work-data-root>
python 03_code/processing/build_window_dataset.py
```

The second command reads `VIDEORAPL_DATA_ROOT`; set it before starting Python. Do not overwrite the distributed processed files if their hashes must remain verifiable.

### 13.4 Train benchmark models

Use a separate `VIDEORAPL_RESULTS_ROOT` and run in dependency order:

```bash
python 03_code/modeling/run_baseline_task_suite.py
python 03_code/modeling/run_deep_learning_suite.py
python 03_code/modeling/run_live_prefix_suite.py
```

The distributed `01_data/splits` assignments remain authoritative. Compare working split outputs against them before comparing metrics.

### 13.5 Find results and weights

Filter `02_results/RESULTS_INDEX.csv` using `results_branch`, `task_id`, `model_family`, `observation_mode`, `prefix_duration_s`, `artifact_type`, `evidence_tier`, or `is_model_weight`. Resolve `artifact_path` from the release root and verify the row’s SHA-256 when integrity matters.

### 13.6 Reuse or regenerate figures

Human-readable images are under `02_results/figures`. Machine-readable plot inputs are under `02_results/figure_data`. Lightweight descriptive summaries are under `01_data/metadata/summaries`.

### 13.7 Consolidate a rerun

After baseline, deep-learning, and live-prefix working outputs exist:

```bash
python 03_code/results_pack/build_consolidated_results.py
```

The configured output is `RESULTS_ROOT/consolidated`. This step summarizes existing outputs and does not retrain models.

### 13.8 Run the live demonstration

Install `03_code/live_app/requirements.txt`, overlay the artifact archive or configure compatible result/model paths, set a writable `VIDEORAPL_APP_ROOT`, then run `03_code/live_app/app.py` on a Linux RAPL-capable system. Sessions, logs, and local models belong outside the release. The application is post-session and demonstration-only; public v1.0.0 artifacts do not include the six informal prototype sessions or timestamp-level ground truth.

## 14. Privacy organization

Exact collection dates, clock times, timestamp-bearing private IDs, personal filesystem paths, usernames, and the private source-to-public mapping are absent from both archives.

The release retains:

- relative `elapsed_time_s` for within-trace analysis;
- anonymous collection-batch grouping;
- within-batch order at trace grain;
- scientifically relevant energy, power, CPU, workload, codec, resolution, phase, status, and condition fields.

`not_applicable` means a field does not apply. `unknown` means it applies but was unavailable. Blank values are reserved for genuinely nullable non-label metadata. `output_mode=null` names the FFmpeg null-output sink and is not missing data.

Operational logs with paths and private acquisition evidence remain outside the release. Binary containers were inspected without executing pickle content. See [`PRIVACY_AND_ETHICS.md`](PRIVACY_AND_ETHICS.md).

## 15. Verified scientific counts

The publication build and independent validator confirm:

| Check | Verified value |
| --- | ---: |
| Raw traces | 589 |
| Controlled traces | 472 |
| Manual traces | 117 |
| Raw sample rows | 1,142,410 |
| Public raw columns | 33 |
| Anonymous collection batches | 13 |
| Active rows used for window construction | 1,025,506 |
| Traces producing windows | 580 |
| Valid traces too short for one window | 9 |
| Windows | 40,163 |
| Controlled windows | 27,268 |
| Manual windows | 12,895 |
| Window length / stride | 50 / 25 samples |
| Engineered features | 83 |
| Sequence tensor | `(40163, 50, 7)` float32 |
| Canonical / exploratory split sets | 8 / 1 |
| Result split references | 34 |
| Indexed result artifacts | 2,781 |
| `terminated_early` traces | 44 |

The clean preprocessing acceptance run independently reproduced the combined row count, active-row count, eligible/too-short traces, branch window counts, feature count, and NPZ shape/dtype.

## 16. Integrity and acceptance status

The release is accepted only when all mandatory checks pass:

- authoritative source contents, sizes, timestamps, and SHA-256 state remain unchanged;
- raw, processed, schema, batch, and task counts match the verified values;
- all manifest paths resolve;
- all public IDs are unique and referentially complete;
- canonical splits are complete and trace-disjoint;
- no result-side split directories exist;
- every split reference resolves and matches canonical hashes;
- every result-index path and SHA-256 resolves;
- all Python and structured JSON parse;
- CLI help, pipeline dry-run, quick inspection, live import, and smoothing tests pass;
- pinned requirements match their authoritative sources;
- privacy scanning reports zero retained path, text, or binary-container hits;
- core and artifact ZIP CRC checks pass;
- the archives have zero overlapping member paths;
- their overlay exactly reconstructs the complete release.

The redacted outcome is recorded in [`build_reports/BUILD_REPORT_release.md`](build_reports/BUILD_REPORT_release.md).

## 17. Archive and file verification

Before extraction, compare both ZIP files against the external `SHA256SUMS.txt` distributed beside them. This guide intentionally does not embed ZIP digests because editing any core documentation changes the core archive hash.

After extraction, use:

```bash
python 03_code/validate_release.py --release-root . --privacy
```

For file-level verification:

- core members: `01_data/metadata/core_sha256_manifest.csv`;
- artifact members: `02_results/artifact_sha256_manifest.csv`;
- complete overlay inventory: `01_data/metadata/release_manifest.csv`.

Each manifest uses POSIX-style release-relative paths.

## 18. Licensing and reuse boundaries

Data, documentation, results, figures, and model artifacts use CC BY 4.0. Code uses MIT. Cite the release using DOI [10.5281/zenodo.21442095](https://doi.org/10.5281/zenodo.21442095) and `CITATION.cff`.

The VideoRAPL licenses do not grant rights to third-party source videos. Xiph and UVG assets are not redistributed. Users must obtain them independently and verify sequence-specific terms.

New collection, processing, model, or app outputs are not automatically part of VideoRAPL v1.0. A derivative release must document changed hardware/software/protocol conditions, apply the public privacy boundary, preserve split provenance, regenerate result indexes and hashes, and use an appropriate new version.

## 19. Recommended reading order

For most researchers:

1. [`../README.md`](../README.md);
2. [`../DATASET_CARD.md`](../DATASET_CARD.md);
3. this organization guide;
4. [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md);
5. [`PREPROCESSING_AND_SPLITS.md`](PREPROCESSING_AND_SPLITS.md);
6. [`TASK_DEFINITIONS.md`](TASK_DEFINITIONS.md) and [`EVIDENCE_TIERS.md`](EVIDENCE_TIERS.md);
7. [`RESULTS_GUIDE.md`](RESULTS_GUIDE.md);
8. [`../03_code/README.md`](../03_code/README.md) and its configuration/workflow guides;
9. [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md), [`PRIVACY_AND_ETHICS.md`](PRIVACY_AND_ETHICS.md), and [`MANUSCRIPT_ALIGNMENT.md`](MANUSCRIPT_ALIGNMENT.md).

This order moves from scientific scope to schemas and assignments, then results, code, and limitations.
