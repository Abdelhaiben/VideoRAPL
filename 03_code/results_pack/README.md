# Results packaging code

`build_consolidated_results.py` reads structured baseline, deep-learning, and live-prefix outputs and produces cross-task tables, figures, and reports. It does not retrain models.

Use a separate writable results tree containing the three completed input branches:

```bash
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
python build_consolidated_results.py
```

Inputs:

```text
$VIDEORAPL_RESULTS_ROOT/baseline/
$VIDEORAPL_RESULTS_ROOT/deep_learning/
$VIDEORAPL_RESULTS_ROOT/live_prefix/
```

Output:

```text
$VIDEORAPL_RESULTS_ROOT/consolidated/
```

Only consolidate results whose task IDs, evidence tiers, and trace-level assignments have been verified. A publication builder must subsequently route publication figures, remove operational logs and repeated split files, rebuild `RESULTS_INDEX.csv`, run privacy checks, and regenerate checksums.

