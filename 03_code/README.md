# VideoRAPL code guide

Start here for all released code. You normally change paths with environment variables, not by editing Python. Collection and training are optional; inspecting the release does not require repeating the experiments.

## Choose what you want to do

| Goal | Read | First command |
| --- | --- | --- |
| Inspect or validate the release | This page and [`examples/inspect_release.py`](#examplesinspect_releasepy) | `python validate_release.py --release-root .. --privacy` |
| Collect controlled traces with original or different videos | [`collection/README.md`](collection/README.md) | `python collection/collect_ffmpeg_batch.py --help` |
| Collect a manually operated application session | [`collection/README.md`](collection/README.md#collect_manual_sessionpy) | `python collection/collect_manual_session.py --help` |
| Rebuild combined tables or windows | [`processing/README.md`](processing/README.md) | `python run_pipeline.py --stage all --dry-run` |
| Train or evaluate models | [`modeling/README.md`](modeling/README.md) | `python modeling/run_baseline_task_suite.py --help` |
| Consolidate completed results | [`results_pack/README.md`](results_pack/README.md) | `python results_pack/build_consolidated_results.py --help` |
| Run the post-session desktop prototype | [`live_app/README.md`](live_app/README.md) | `python live_app/copy_models.py --help` |

Shared manuals have distinct roles:

- [`CONFIGURATION.md`](CONFIGURATION.md): paths, media catalog/layout, Linux RAPL prerequisites, and editable versus fixed settings;
- [`WORKFLOWS.md`](WORKFLOWS.md): complete multi-stage procedures;
- [`SCRIPT_REFERENCE.md`](SCRIPT_REFERENCE.md): concise index of every runnable script and its detailed usage card.

Scientific definitions are in [`../04_docs`](../04_docs), especially [`COLLECTION_PROTOCOL.md`](../04_docs/COLLECTION_PROTOCOL.md), [`PREPROCESSING_AND_SPLITS.md`](../04_docs/PREPROCESSING_AND_SPLITS.md), [`TASK_DEFINITIONS.md`](../04_docs/TASK_DEFINITIONS.md), and [`REPRODUCIBILITY.md`](../04_docs/REPRODUCIBILITY.md).

## Safety and schema boundary

Treat the extracted release as a verified reference. Validation, dry-run, inspection, and the smoothing test are read-only. Collection, preprocessing, training, consolidation, model copying, and the desktop application write files; point them at separate work roots.

Collector outputs are private acquisition records. They contain wall-clock timestamps, local media paths, and private run identifiers. They are not the public `trace_id`/`elapsed_time_s` schema and must not be published directly.

## Environment

Create an isolated environment from `03_code` and install the unchanged paper-pinned requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PowerShell activation:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install `live_app/requirements.txt` only for the optional desktop interface. Do not regenerate either requirements file. The main pinned file has SHA-256 `420B5EA561271A6EE56BEAAA94AC1503D48E28EEAD5C840D69B788916D86D278`.

## Paths: set these instead of editing code

| Variable | Release-relative default | Used for |
| --- | --- | --- |
| `VIDEORAPL_DATA_ROOT` | `../01_data` | Raw traces, metadata, splits, derived tables, and processed windows |
| `VIDEORAPL_RESULTS_ROOT` | `../02_results` | Baseline, deep-learning, live-prefix, consolidated, and figure outputs |
| `VIDEORAPL_MEDIA_ROOT` | `$VIDEORAPL_DATA_ROOT/source_media` | Non-distributed source videos for new FFmpeg collection |
| `VIDEORAPL_APP_ROOT` | `live_app` | Writable application models, sessions, and logs |

The defaults make an extracted release readable. Override them before any writable run. Do not insert a personal absolute path into a released script. See [`CONFIGURATION.md`](CONFIGURATION.md) for Linux and PowerShell examples.

## Top-level runnable-script cards

### `validate_release.py`

**Purpose:** validate release counts, schemas, identifiers, splits, paths, result hashes, and optional privacy conditions.

**Platform:** Windows or Linux with the pinned main environment.

**Input:** a complete extracted release root. **Output:** status and errors on stdout; no intentional writes. **Path configuration:** use `--release-root`; environment roots are not needed for this command.

```bash
python validate_release.py --release-root .. --privacy
```

**Safe changes:** `--release-root` and whether the stricter `--privacy` scan runs. **Keep fixed:** expected public schemas, identifiers, split/hash rules, and scientific acceptance counts when validating v1.0.0. **Limitations:** this validator reports problems; it does not repair a release.

### `run_pipeline.py`

**Purpose:** dispatch or preview the public stages `validate`, `combine`, `windows`, `baseline`, `deep-learning`, `live-prefix`, `consolidate`, or `all`.

**Platform:** Windows or Linux, except delegated collection/live hardware requirements. **Inputs/outputs:** delegated to the selected stage and configured roots. **Path configuration:** set the relevant `VIDEORAPL_*_ROOT` variables before non-dry runs. `validate` and `--dry-run` are read-only; all other stages write.

```bash
python run_pipeline.py --stage all --dry-run
python run_pipeline.py --stage validate
```

**Safe changes:** select one stage or add `--dry-run`. **Keep fixed:** stage order and the delegated stage's published settings when reproducing results. **Limitations:** it orchestrates existing scripts; it does not make incompatible inputs compatible or turn working outputs into a public release.

### `examples/inspect_release.py`

**Purpose:** demonstrate safe manifest inspection, NPZ loading with `allow_pickle=False`, and joining windows to a canonical task split without training.

**Platform:** Windows or Linux with NumPy. **Inputs:** extracted release metadata, processed windows, and a selected canonical split. **Output:** verified counts on stdout; no writes. **Path configuration:** use `--release-root` and `--task`.

```bash
python examples/inspect_release.py --release-root .. --task task_workload_all
```

**Safe changes:** select another extracted root or canonical task. **Keep fixed:** safe NPZ loading and canonical trace-level joins. **Limitations:** this is an inspection example, not a benchmark runner or accuracy test.

### `tests/test_smoothing.py`

**Purpose:** run lightweight assertions for confidence thresholding, rolling voting, workload transitions, and short-segment merging.

**Platform:** Windows or Linux with the live-app Python modules importable. **Inputs:** synthetic in-memory predictions. **Output:** pass/fail on stdout; no model loading or training. **Path configuration:** none.

```bash
python tests/test_smoothing.py
```

**Safe changes:** add new synthetic behavior cases while preserving existing assertions. **Keep fixed:** existing expected smoothing behavior when comparing v1.0.0. **Limitations:** the test does not validate model accuracy, RAPL collection, or the informal prototype sessions.

## Code branches

| Directory | Detailed contents |
| --- | --- |
| [`collection`](collection/README.md) | Controlled FFmpeg collection, arbitrary-media setup, manual sessions, and RAPL helpers |
| [`processing`](processing/README.md) | Private audit/combine boundary and public combined/window/figure stages |
| [`modeling`](modeling/README.md) | Baseline, sequence-model, and prefix-suite cards with fixed settings |
| [`results_pack`](results_pack/README.md) | Result consolidation without retraining |
| [`live_app`](live_app/README.md) | Post-session hierarchy, model setup, runtime paths, and module roles |
| `examples` | Read-only inspection example documented above |
| `tests` | Lightweight smoothing assertions documented above |

## Reproducibility limits

The distributed results and canonical trace assignments remain the reference evidence. Reruns can vary across hardware and numerical backends. Historical runners may materialize operational split copies in the work results tree; compare them with `01_data/splits/<task_id>` and never substitute random window-level splitting. Any change to media, schema, labels, windows, features, task definitions, splits, or hyperparameters defines a new experiment and must be documented as such.
