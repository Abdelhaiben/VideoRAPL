# Results Guide

`02_results/reference` in the core archive contains compact benchmark tables and selected manuscript figures. The companion artifact archive adds the complete `baseline`, `deep_learning`, `live_prefix`, `consolidated`, `figures`, and `figure_data` trees plus model weights. `02_results/RESULTS_INDEX.csv` indexes every artifact by branch, inferred task, type, evidence tier, weight status, and size.

Operational logs and redundant plain-text classification reports are excluded. Their reusable metrics remain in structured CSV/JSON outputs. Local path fields and legacy trace identifiers in retained text artifacts are rewritten to release-relative paths and public trace IDs. Model binaries are scanned for printable personal-path markers before release.

## Canonical split references

Full experiment folders contain `split_reference.json` rather than copied assignment CSVs. Every reference names and hashes the authoritative task files under `01_data/splits`. `RESULTS_INDEX.csv` uses an explicit task registry and includes artifact SHA-256 values.
