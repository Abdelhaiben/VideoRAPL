# VideoRAPL v1.0 Publication Build Report

## Technical summary

**PASS.** The release satisfies the manuscript-aligned data, privacy, split-integrity, code, documentation, source-immutability, and checksum gates. Archive verification status: **PASS (CRC, non-overlap, and overlay membership)**.

| Release component | Files | Bytes |
| --- | --- | --- |
| 01_data | 695 | 1625516532 |
| 02_results | 2799 | 678252033 |
| 03_code | 41 | 779632 |
| 04_docs | 17 | 72136 |
| ARTIFACTS_README.md | 1 | 432 |
| CHANGELOG.md | 1 | 583 |
| CITATION-artifacts.cff | 1 | 478 |
| CITATION.cff | 1 | 478 |
| DATASET_CARD.md | 1 | 2557 |
| LICENSE-artifacts.txt | 1 | 18657 |
| LICENSE-code.txt | 1 | 1075 |
| LICENSE-data.txt | 1 | 18657 |
| README.md | 1 | 3941 |

| Distribution | Files | Uncompressed bytes |
| --- | --- | --- |
| Core archive members | 771 | 549173961 |
| Artifact archive members | 2790 | 1755493230 |
| Complete overlay | 3561 | 2304667191 |

## Quality gates

- Raw traces: 589; rows: 1,142,410; audit failures: 0.
- Processed windows: 40,163; features: 83; sequence shape: `(40163, 50, 7)` float32.
- Splits: eight canonical plus one exploratory; trace leakage: 0.
- Temporal metadata: 13 anonymous batches; exact dates/times absent; canonical splits explicitly not batch-held-out.
- Privacy: zero retained text, path, or binary-container hits.
- Manifest paths: all resolve; public identifiers are unique and referentially complete.
- Organization: canonical task/path vocabulary, populated 33-column/83-feature data dictionary, split references, and hashed results index pass.
- Documentation: the canonical organization guide matches the release tree and public pipeline vocabulary; all relative Markdown links resolve.
- Code: all Python files parse; configured runtime roots and lightweight assertions pass.
- Clean preprocessing reproduction: packaged `combine` plus `windows` rebuilt 1,142,410 rows and 40,163 windows (580 producing traces, 9 too short, 83 features, `(40163, 50, 7)` float32) in a separate internal workspace.
- Source immutability: 5,210 authoritative files, 3,991,184,961 bytes, identical before/after state digest.
- Archive manifests exclude themselves by design; final ZIP hashes are stored in the external `SHA256SUMS.txt` to avoid self-reference.

## Publication metadata

Data, documentation, results, figures, and model artifacts use CC BY 4.0; code uses MIT. `CITATION.cff` identifies Abdelhai Benmoussa, Northwestern Polytechnical University. DOI, repository URL, ORCID, and release date remain intentionally absent until public deposit; adding them requires regenerating manifests and archives.
