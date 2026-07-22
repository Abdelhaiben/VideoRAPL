# VideoRAPL v1.0

VideoRAPL is a dataset and benchmark for inferring video workloads from Intel RAPL processor-domain power traces. The public release contains 589 privacy-reviewed traces (472 controlled FFmpeg and 117 manual real-world captures), 1,142,410 sample rows, eight canonical trace-level benchmark split sets, one exploratory binary split, and 40,163 model windows. Exact collection timestamps and timestamp-bearing run identifiers are not distributed.

> **Repository scope:** This GitHub repository is the lightweight source and documentation mirror. It contains the public code, documentation, schemas, release metadata, consolidated reference tables, and selected paper figures. Dataset payloads, canonical split CSVs, complete experiment outputs, model weights, and ZIP archives are distributed through the archival record.

> **Post-release documentation clarification:** The default branch now documents the prototype hierarchy already present in the archived `v1.0.0` code. This clarification does not modify the `v1.0.0` tag, Zenodo archives, scientific results, or checksums.

## Release identifiers

- DOI: [10.5281/zenodo.21442095](https://doi.org/10.5281/zenodo.21442095)
- Archival record: [Zenodo record 21442095](https://zenodo.org/records/21442095)
- Version and release date: `1.0.0` — `2026-07-19`

## Downloads

- `VideoRAPL_v1.0-core.zip` contains sanitized traces, canonical splits, processed windows, reference results, code, and documentation.
- `VideoRAPL_v1.0-artifacts.zip` overlays the same `VideoRAPL_v1.0` directory with large derived tables, full experiment outputs, figures, and model weights.

The core archive is sufficient for inspection, training, and evaluation. Extract the artifact archive over the core only when the large reproducibility artifacts are needed; the archives have no conflicting member paths.

The ZIP files are intentionally not committed to Git. Download and verify them from the [Zenodo archival record](https://doi.org/10.5281/zenodo.21442095); this repository remains the source, documentation, schema, and lightweight reference-results mirror.

For the complete directory map, archive membership, data lineage, identifier relationships, code paths, and researcher workflows, read the canonical [Detailed Release Organization Guide](04_docs/RELEASE_STRUCTURE.md).

## Where to start

You do not need to read every document. Choose the path that matches your goal:

| Goal | Start here | Then read only if needed |
| --- | --- | --- |
| Understand the dataset quickly | [DATASET_CARD.md](DATASET_CARD.md) | [Known limitations](04_docs/KNOWN_LIMITATIONS.md) |
| Inspect files or run validation | [Code guide](03_code/README.md) | [Reproducibility](04_docs/REPRODUCIBILITY.md) |
| Collect new traces or use different source videos | [Collection code](03_code/collection/README.md) | [Configuration](03_code/CONFIGURATION.md) and [collection protocol](04_docs/COLLECTION_PROTOCOL.md) |
| Rebuild preprocessing products | [Processing code](03_code/processing/README.md) | [Preprocessing and splits](04_docs/PREPROCESSING_AND_SPLITS.md) |
| Retrain benchmark models | [Modeling code](03_code/modeling/README.md) | [Task definitions](04_docs/TASK_DEFINITIONS.md) |
| Find or interpret a result | [Results guide](04_docs/RESULTS_GUIDE.md) | [Evidence tiers](04_docs/EVIDENCE_TIERS.md) |
| Understand every directory and archive | [Release structure](04_docs/RELEASE_STRUCTURE.md) | [Naming conventions](04_docs/NAMING_CONVENTIONS.md) |

The remaining files under `04_docs` are scientific reference and maintainer evidence, not a required reading sequence. Build reports remain grouped separately so they do not interrupt ordinary navigation.

## Dataset at a glance

| Item | Value |
|---|---:|
| Controlled FFmpeg traces | 472 |
| Manual real-world traces | 117 |
| Total traces / sample rows | 589 / 1,142,410 |
| Recorded duration | 32.047 hours |
| Window-producing / too-short traces | 580 / 9 |
| Windows | 40,163 |
| Window design | 50 samples, stride 25 |
| Engineered features | 83 |
| Split policy | trace-level 70/15/15, random state 42 |

Forty-four traces marked `terminated_early` remain valid for window-based inference but must not be used for energy-to-completion comparisons.

## Quick start

The repository checkout alone supports code inspection and command discovery:

```powershell
python -m pip install -r 03_code/requirements.txt
python 03_code/run_pipeline.py --help
python 03_code/run_pipeline.py --stage all --dry-run
```

Full validation and data inspection require the core archive to be extracted as the release root:

```powershell
python 03_code/validate_release.py --release-root .
python 03_code/examples/inspect_release.py --release-root .
```

Before running a writable stage, read `03_code/README.md`, `03_code/CONFIGURATION.md`, and `03_code/WORKFLOWS.md`. Configure alternate locations with `VIDEORAPL_DATA_ROOT`, `VIDEORAPL_RESULTS_ROOT`, `VIDEORAPL_MEDIA_ROOT`, and `VIDEORAPL_APP_ROOT`. Source video files are not distributed.

## Layout

- `01_data/metadata`: schemas, public trace manifest, audits, summaries, and release inventories included in Git.
- `01_data/{raw,splits,processed,derived}`: archive-only data payloads intentionally excluded from Git.
- `02_results/{reference,consolidated}`: lightweight manuscript-aligned benchmark tables and selected figures included in Git.
- `02_results/RESULTS_INDEX.csv`: hashed catalog of the complete archival results; indexed artifact paths require the archival release.
- `02_results/{baseline,deep_learning,live_prefix,figures,figure_data}`: archive-only full results and supporting artifacts.
- `03_code`: collection, processing, modeling, results packaging, and live application scripts.
- `04_docs`: methods, schemas, provenance, limitations, ethics, and reproducibility guidance; detailed build reports remain in the archives.

## Evidence scope

Controlled FFmpeg results provide the strongest evidence. Workload and VLC tasks are bounded to this single machine and protocol. YouTube resolution results are exploratory, and video-versus-baseline results are demonstration-only. RAPL values cover processor domains rather than whole-system or wall-plug energy.

## Author

**Abdelhai Benmoussa**<br>
Creator and maintainer of VideoRAPL

VideoRAPL was independently designed, collected, implemented, evaluated, documented, and released by Abdelhai Benmoussa as part of his undergraduate research at Northwestern Polytechnical University. He is the sole creator, dataset author, repository author, and current maintainer of VideoRAPL v1.0.

## Citation and licenses

Cite the release using DOI [10.5281/zenodo.21442095](https://doi.org/10.5281/zenodo.21442095) and `CITATION.cff`. Data, documentation, results, figures, and model artifacts are licensed under CC BY 4.0. Code is licensed under MIT. Third-party source videos are excluded and remain subject to their own terms.

## Anonymous collection batches

Exact dates and clock times remain private. `trace_manifest.csv` provides 13 anonymous collection batches and within-batch order so users can diagnose batch effects. Canonical benchmark splits remain trace-disjoint random-state-42 assignments and are not batch-held-out evaluations.
