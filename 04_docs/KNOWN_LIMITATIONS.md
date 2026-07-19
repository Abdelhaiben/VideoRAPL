# Known Limitations

- Single Intel Core i5-8300H machine and collection configuration.
- No demonstrated transfer across processors, operating systems, firmware, applications, or background-load regimes.
- RAPL processor-domain energy is not whole-system or wall-plug energy.
- `uncore` is a platform sub-domain and not a dedicated-GPU measurement.
- Overlapping windows are correlated; only trace-level splits are valid.
- Forty-four terminated traces cannot support energy-to-completion comparisons.
- Nine valid traces are too short for a 50-sample window.
- YouTube resolution labels are exploratory and network delivery was not fully controlled.
- Source videos are excluded and must be obtained under their original terms.

- Canonical splits are trace-disjoint but not batch-held-out; anonymous batch metadata is supplied for sensitivity analysis.
- Collection-day and source/workload coverage are not perfectly balanced, so batch effects remain a possible confound.
