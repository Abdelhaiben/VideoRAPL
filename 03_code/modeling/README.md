# Modeling code

These are full experiment runners, not lightweight examples. Run them from `03_code` with a work data tree containing the published processed interface and canonical split directories. Always set `VIDEORAPL_RESULTS_ROOT` to a separate writable directory; never train into the distributed reference-results tree.

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results
```

For paper comparison, run baseline, deep learning, and live prefix in that order. The authoritative assignments remain `01_data/splits/<task_id>` even when historical runners create operational copies under working results.

## `run_baseline_task_suite.py`

**Purpose:** train and evaluate the classical benchmark suite across the eight canonical tasks.

**Platform:** Windows or Linux with the pinned main environment; CPU and memory requirements depend on the selected estimators.

**Inputs:** `$VIDEORAPL_DATA_ROOT/processed/window_features.csv`, `window_manifest.csv`, and canonical task assignments under `$VIDEORAPL_DATA_ROOT/splits`.

**Outputs:** `$VIDEORAPL_RESULTS_ROOT/baseline`, including task metrics, figures, serialized estimators, reports, summaries, logs, and operational split copies.

```bash
python modeling/run_baseline_task_suite.py
```

**Path configuration:** `VIDEORAPL_DATA_ROOT` and `VIDEORAPL_RESULTS_ROOT` are read when Python starts.

**Safe changes for a new experiment:** use a new results root; edit `TASK_FOLDER_NAMES` only when defining a separately documented task; change candidate estimators or hyperparameters only with new result provenance.

**Keep fixed for paper comparison:** `TRAIN_FRACTION=0.70`, `VAL_FRACTION=0.15`, `TEST_FRACTION=0.15`, `RANDOM_STATE=42`, target/subset definitions, public features, canonical trace assignments, and validation-selection/test-reporting policy.

**Limitations:** training can be CPU- and memory-intensive. A fixed random state does not remove all platform/library nondeterminism. Serialized models require trusted matching dependencies.

## `run_deep_learning_suite.py`

**Purpose:** train and evaluate 1D-CNN and CNN-LSTM sequence models on the same canonical tasks.

**Platform:** Windows or Linux with a compatible PyTorch backend; CPU/GPU behavior can differ.

**Inputs:** `$VIDEORAPL_DATA_ROOT/processed/window_sequences.npz`, `window_manifest.csv`, `window_channel_names.json`, canonical splits, and `$VIDEORAPL_RESULTS_ROOT/baseline` when baseline assignments/metadata are reused.

**Outputs:** `$VIDEORAPL_RESULTS_ROOT/deep_learning`, including weights, class mappings, normalization metadata, histories, metrics, figures, reports, summaries, logs, and operational split copies.

```bash
python modeling/run_deep_learning_suite.py
```

**Path configuration:** set `VIDEORAPL_DATA_ROOT` and `VIDEORAPL_RESULTS_ROOT` before starting Python.

**Safe changes for a new experiment:** use another results root; edit `TASK_FOLDER_NAMES`, architectures, optimizer, or training constants only as a newly named and documented experiment.

**Keep fixed for paper comparison:** sequence shape/channel order, trace assignments, seed 42, maximum 60 epochs, batch size 128, patience 10, learning rate `1e-3`, target definitions, validation selection, and test reporting.

**Limitations:** full reruns are computationally expensive and backend-sensitive. CPU/GPU and library differences can change optimization even when seeds match. Do not load untrusted `.pt` files.

## `run_live_prefix_suite.py`

**Purpose:** evaluate how early workload information is available using shorter prefixes and the full-seven versus RAPL-only attacker-four channel settings.

**Platform:** Windows or Linux with the pinned numerical/plotting environment and a compatible training backend.

**Inputs:** the processed sequence NPZ, window manifest, channel-order JSON, `$VIDEORAPL_RESULTS_ROOT/deep_learning`, `$VIDEORAPL_RESULTS_ROOT/baseline`, and canonical splits.

**Outputs:** `$VIDEORAPL_RESULTS_ROOT/live_prefix/mode_{full7,attacker4}/<task_id>/prefix_{1s,2s,3s,5s}` plus shared comparison tables and reports.

```bash
python modeling/run_live_prefix_suite.py
```

**Path configuration:** set `VIDEORAPL_DATA_ROOT` and `VIDEORAPL_RESULTS_ROOT` before starting Python.

**Safe changes for a new experiment:** use a new results root; alter `PREFIX_REQUESTS`, feature modes, or task registry only when creating a separately documented evaluation.

**Keep fixed for paper comparison:** prefixes 1/2/3/5 seconds, `FULL7_CHANNELS`, `ATTACKER4_CHANNELS`, canonical assignments, model-selection rules, and task/evidence definitions.

**Limitations:** prefix experiments are fixed-window offline evaluations. They do not demonstrate continuous streaming accuracy, timestamp-accurate surveillance, or deployment robustness.

## What not to edit as a path fix

Do not replace paths in Python with personal absolute locations. Set the two environment variables instead. Do not rename `trace_id`, `window_dataset_index`, `window_id`, canonical task directories, or split files. If the processed interface or task definitions change, generate a new dataset/result version rather than overwriting v1.0.0 evidence.

See [`../CONFIGURATION.md`](../CONFIGURATION.md) for shared roots and [`../WORKFLOWS.md`](../WORKFLOWS.md) for work-tree preparation and verification.
