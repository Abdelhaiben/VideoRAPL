# Results packaging code

## `build_consolidated_results.py`

**Purpose:** read completed structured benchmark outputs and build cross-task tables, figures, and reports. It summarizes existing evidence and does not train or evaluate models.

**Platform:** Windows or Linux with the pinned main environment.

**Inputs:**

```text
$VIDEORAPL_RESULTS_ROOT/baseline/
$VIDEORAPL_RESULTS_ROOT/deep_learning/
$VIDEORAPL_RESULTS_ROOT/live_prefix/
```

**Outputs:** `$VIDEORAPL_RESULTS_ROOT/consolidated`, including task summaries, comparison tables, figures, and reports.

**Path configuration:** set `VIDEORAPL_RESULTS_ROOT` to a separate writable results tree before Python starts.

```bash
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
python results_pack/build_consolidated_results.py
```

**Safe changes for a new experiment:** use another results root; extend `TASK_METADATA` or task ordering only when the upstream task and evidence tier are also documented; customize presentation only if quoted numbers and figure provenance are rechecked.

**Keep fixed for paper comparison:** canonical task IDs, evidence tiers, metric definitions, validation-selected model policy, split references, and source result tables.

**Limitations:** consolidation cannot repair invalid splits, missing provenance, incompatible task definitions, or unsupported claims. Only consolidate results after verifying their canonical trace assignments. Publication packaging is a separate maintainer operation that removes operational logs and duplicate splits, rekeys private paths/IDs, rebuilds `RESULTS_INDEX.csv`, performs privacy checks, and regenerates checksums.
