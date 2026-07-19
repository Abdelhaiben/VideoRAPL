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
| Prototype performs no inference during collection | `03_code/live_app/app.py` (`AnalysisWorker`, `finish_and_analyze`) and `collector.py` (`CollectorThread.run`) |
| Prototype uses 50-sample windows, stride 25, and threshold 0.55 | `03_code/live_app/config.py` and `analyzer.py` |
| Workload prediction precedes optional attribute inference | `03_code/live_app/analyzer.py` (`_build_prediction_windows`) |
| Only YouTube and VLC trigger resolution models | `03_code/live_app/analyzer.py`, `ensemble.py`, and released task class mappings |
| Rolling voting, switch-hysteresis logic, and short-segment merging | `03_code/live_app/postprocessing/smoothing.py`; default switch confirmation is one window |
| Exact five-family prototype ensemble | Model families exist in results, but the default loader selects the first model-bearing root and no public session manifest records the active set |
| Six sessions, approximately 26 minutes, and 17 predicted segments | No public session-level artifact; narrative is demonstration-only and cannot be independently verified from v1.0.0 |

The manuscript draft itself is intentionally not distributed so that repository artifacts do not silently diverge from a later accepted paper version.

The archived code definitively implements a post-session hierarchy: workload first, optional YouTube/VLC resolution second, then smoothing and segment construction. The public release does not retain timestamp-level ground truth, the six informal session records, or informal YouTube-resolution checks. This mapping is a post-release documentation clarification; it does not change the archived release or elevate those observations to formal evaluation evidence.
