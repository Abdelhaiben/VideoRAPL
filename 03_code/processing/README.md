# Processing code

Processing has two schema boundaries. `audit_collected_traces.py` and `combine_collected_traces.py` inspect private collection outputs. `build_combined_tables.py` and `build_window_dataset.py` operate on the canonical public schema using `trace_id` and `elapsed_time_s`.

Use a separate writable `VIDEORAPL_DATA_ROOT` for all rebuilds. Copy the public `raw` branches, `metadata/trace_manifest.csv`, and canonical `splits` into it first.

```bash
export VIDEORAPL_DATA_ROOT=/path/to/videorapl-work/01_data
python build_combined_tables.py --data-root "$VIDEORAPL_DATA_ROOT"
python build_window_dataset.py
```

The combined-table stage writes `derived/all_samples.csv`, `ffmpeg_samples.csv`, and `manual_samples.csv`. The window stage writes 50-sample, stride-25 sequences, 83 features, a window manifest, channel metadata, and a normalized summary under `processed`. Its path-bearing log is private work evidence and must not be distributed.

For new private acquisition data:

```bash
python audit_collected_traces.py --root "$VIDEORAPL_DATA_ROOT/raw" --out "$VIDEORAPL_DATA_ROOT" --branch all --fail-on-error
python combine_collected_traces.py --root "$VIDEORAPL_DATA_ROOT/raw" --generated "$VIDEORAPL_DATA_ROOT" --branch all --include-warnings false
```

These historical scripts do not complete the public privacy/ID transformation. See [`../WORKFLOWS.md`](../WORKFLOWS.md) for the full boundary and expected products.

