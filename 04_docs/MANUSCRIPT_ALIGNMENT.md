# Manuscript Alignment

| Manuscript claim | Release evidence |
|---|---|
| 589 traces; 472 controlled and 117 manual | `01_data/metadata/trace_manifest.csv` |
| 1,142,410 sample rows and 32.047 hours | trace manifest and metadata summaries |
| 580 window-producing and nine too-short traces | trace manifest and `window_build_summary.json` |
| 40,163 windows; 27,268 controlled and 12,895 manual | `window_manifest.csv` and build summary |
| 50-sample windows, stride 25, seven channels, 83 features | processed metadata, channel order, and feature schema |
| Trace-level 70/15/15, random state 42 | per-task `split_summary.json` and assignment CSVs |
| Forty-four terminated-early traces | trace manifest and terminated-early summary |
| Benchmark results and evidence tiers | `02_results/reference`, `RESULTS_INDEX.csv`, and `EVIDENCE_TIERS.md` |

The manuscript draft itself is intentionally not distributed so that repository artifacts do not silently diverge from a later accepted paper version.
