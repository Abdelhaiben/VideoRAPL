# Modeling code

The three full experiment runners reproduce the classical baseline, sequence-model, and short-prefix analyses. Set `VIDEORAPL_DATA_ROOT` to a working data tree containing the processed products and canonical splits. Set `VIDEORAPL_RESULTS_ROOT` to a separate writable results tree so distributed reference results are not overwritten.

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
export VIDEORAPL_RESULTS_ROOT=/path/to/videorapl-work/02_results

python run_baseline_task_suite.py
python run_deep_learning_suite.py
python run_live_prefix_suite.py
```

Run them in that order: deep learning can reuse baseline assignments, and live-prefix evaluation can reuse deep-learning/baseline products. Full training is computationally expensive and backend-sensitive.

The authoritative assignments remain `01_data/splits/<task_id>`. Historical runners may create operational split copies in the working results directory. Before comparing scores, verify trace membership against the canonical assignment; random window-level splitting is invalid. Do not publish a rerun as equivalent if hardware, backend, dependency versions, hyperparameters, task labels, or split hashes differ.

See [`../CONFIGURATION.md`](../CONFIGURATION.md) for fixed paper settings and [`../WORKFLOWS.md`](../WORKFLOWS.md) for inputs, outputs, and comparison rules.

