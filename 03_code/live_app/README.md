# Live application

The optional application samples Linux Intel RAPL counters, builds the seven-channel 50-sample representation, loads compatible trained models, smooths window predictions, and displays a demonstration timeline.

## Configure and run

```bash
python -m pip install -r requirements.txt
export VIDEORAPL_RESULTS_ROOT=/path/to/results-containing-compatible-weights
export VIDEORAPL_APP_ROOT=/path/to/videorapl-live-runtime
python app.py
```

Run that command from `live_app`, or use `python live_app/app.py` from `03_code`. `VIDEORAPL_APP_ROOT` must be writable. The application creates local `models`, `sessions`, and logs there; keep them outside the release and out of version control.

Linux RAPL access and domain availability are required. Runtime model locations, thresholds, voting behavior, segment duration, sampling settings, labels, and RAPL domains are defined in `config.py`. Changing them changes application behavior and must be documented during evaluation.

## Test smoothing without starting the app

From `03_code`:

```bash
python tests/test_smoothing.py
```

The application is demonstration-only. It is not a validated energy meter, production monitoring service, or security control, and its predictions must not be generalized beyond compatible hardware, collection conditions, tasks, and model artifacts.

