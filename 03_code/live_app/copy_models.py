"""Helper script for copying thesis model artifacts into the app's local models folder."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from config import (
    BASELINE_ROOT_PATH,
    DL_CORE_ROOT_PATH,
    FEATURE_CHANNELS,
    LIVE_PREFIX_ROOT_PATH,
    LOCAL_MODELS_DIR_PATH,
    ensure_runtime_directories,
)

logger = logging.getLogger(__name__)

METADATA_FILENAMES = (
    "scaler.joblib",
    "label_encoder.joblib",
    "class_mapping.json",
    "normalization_params.json",
    "task_summary.json",
    "prefix_summary.json",
)
SKIP_JOBLIB_FILENAMES = {"scaler.joblib", "label_encoder.joblib"}
MODEL_MANIFEST_FILENAME = "model_manifest.json"
GENERATED_WEIGHTS_FILENAME = "weights.json"
TASK_FOLDERS = {
    "workload": "task_workload_all",
    "youtube_resolution": "task_youtube_resolution",
    "vlc_resolution": "task_vlc_resolution",
}
TASK_SPECS = {
    task_name: {"target_dir": LOCAL_MODELS_DIR_PATH / task_name}
    for task_name in TASK_FOLDERS
}


@dataclass
class SourceBundle:
    """One discovered thesis output bundle that may contain models and metadata."""

    label: str
    root: Path
    model_dirs: list[Path] = field(default_factory=list)
    metadata_dirs: list[Path] = field(default_factory=list)
    feature_channels: list[str] = field(default_factory=list)
    normalization_params: dict = field(default_factory=dict)
    model_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class TaskCopyResult:
    """Summary of copied files for one task."""

    task_name: str
    target_dir: Path
    copied_files: list[Path] = field(default_factory=list)
    skipped_files: list[Path] = field(default_factory=list)
    missing_sources: list[Path] = field(default_factory=list)
    discovered_sources: list[Path] = field(default_factory=list)


def setup_console_logging(verbose: bool = False) -> None:
    """Configure console logging for the helper script."""

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s | %(message)s")


def copy_file(source_path: Path, target_path: Path, overwrite: bool) -> bool:
    """Copy one file into the target location and return whether it changed."""

    if target_path.exists() and not overwrite:
        logger.info("Keeping existing file: %s", target_path)
        return False

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)
    logger.info("Copied %s -> %s", source_path, target_path)
    return True


def read_json(path: Path) -> dict | list | None:
    """Read one JSON file safely."""

    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        logger.warning("Unable to read JSON file %s: %s", path, exc)
        return None


def canonical_model_name(model_name: str) -> str:
    """Normalize known model identifiers so local metadata stays stable."""

    normalized = model_name.lower().replace("-", "_")
    if normalized in {"1dcnn", "model_1dcnn", "best_weights_1dcnn"}:
        return "cnn_1d"
    if normalized in {"cnnlstm", "cnn_lstm", "model_cnnlstm", "best_weights_cnnlstm"}:
        return "cnn_lstm"
    if normalized in {"rf", "rf_workload", "randomforest", "random_forest"}:
        return "random_forest"
    if normalized in {"gradientboosting", "gradient_boosting"}:
        return "gradient_boosting"
    return normalized


def build_model_identifier(base_name: str, feature_channels: list[str], model_path: Path) -> str:
    """Create a stable local identifier that distinguishes power-only models."""

    if len(feature_channels) == 4:
        return f"{base_name}_attacker4"
    if model_path.stem.lower() == "model" and len(feature_channels) == len(FEATURE_CHANNELS):
        return f"{base_name}_full7"
    return base_name


def extract_weights(payload: dict | list | None) -> tuple[dict[str, float], float | None]:
    """Extract per-model macro-F1 weights from a task or prefix summary."""

    if not isinstance(payload, dict):
        return {}, None

    weights: dict[str, float] = {}

    model_summaries = payload.get("model_summaries")
    if isinstance(model_summaries, list):
        for model_summary in model_summaries:
            model_name = model_summary.get("model_name")
            if not model_name:
                continue

            weight_value = None
            for split_name in ("test", "validation"):
                metrics = ((model_summary.get("splits") or {}).get(split_name) or {}).get("metrics") or {}
                if isinstance(metrics.get("macro_f1"), (int, float)):
                    weight_value = float(metrics["macro_f1"])
                    break

            if weight_value is not None:
                key_text = str(model_name)
                weights[key_text] = weight_value
                weights[canonical_model_name(key_text)] = weight_value

    chosen_model_name = payload.get("chosen_model_name")
    prefix_test_macro_f1 = payload.get("test_macro_f1")
    if chosen_model_name and isinstance(prefix_test_macro_f1, (int, float)):
        key_text = str(chosen_model_name)
        weights[key_text] = float(prefix_test_macro_f1)
        weights[canonical_model_name(key_text)] = float(prefix_test_macro_f1)

    default_weight = None
    for key in ("macro_f1", "test_macro_f1", "weight"):
        if isinstance(payload.get(key), (int, float)):
            default_weight = float(payload[key])
            break

    if default_weight is None and isinstance(payload.get("metric_summary"), dict):
        metric_summary = payload["metric_summary"]
        for key in ("best_test_macro_f1", "best_validation_macro_f1"):
            if isinstance(metric_summary.get(key), (int, float)):
                default_weight = float(metric_summary[key])
                break

    return weights, default_weight


def resolve_bundle_feature_channels(root: Path, metadata_dirs: list[Path]) -> tuple[list[str], dict]:
    """Resolve the feature channel order and normalization payload for one bundle."""

    normalization_path = find_metadata_path(metadata_dirs, "normalization_params.json")
    normalization_payload = read_json(normalization_path) if normalization_path else None
    if isinstance(normalization_payload, dict):
        channels = normalization_payload.get("channels")
        if isinstance(channels, list) and channels:
            return [str(channel) for channel in channels], normalization_payload

    prefix_summary_path = find_metadata_path(metadata_dirs, "prefix_summary.json")
    prefix_summary_payload = read_json(prefix_summary_path) if prefix_summary_path else None
    if isinstance(prefix_summary_payload, dict):
        channels = prefix_summary_payload.get("feature_channels")
        if isinstance(channels, list) and channels:
            return [str(channel) for channel in channels], normalization_payload or {}

    if "attacker4" in str(root).lower():
        return list(FEATURE_CHANNELS[:4]), normalization_payload or {}

    return list(FEATURE_CHANNELS), normalization_payload or {}


def resolve_bundle_weights(metadata_dirs: list[Path]) -> dict[str, float]:
    """Resolve the merged model weights available inside one bundle."""

    merged_weights: dict[str, float] = {}
    for summary_name in ("task_summary.json", "prefix_summary.json"):
        summary_path = find_metadata_path(metadata_dirs, summary_name)
        payload = read_json(summary_path) if summary_path else None
        weights, default_weight = extract_weights(payload)
        merged_weights.update(weights)
        if default_weight is not None:
            merged_weights.setdefault("default_weight", float(default_weight))
    return merged_weights


def discover_task_bundles(task_name: str) -> tuple[list[SourceBundle], list[Path]]:
    """Discover candidate task bundles across local thesis output layouts."""

    task_folder = TASK_FOLDERS[task_name]
    discovered: list[SourceBundle] = []
    missing: list[Path] = []

    direct_roots = [
        ("dl_core", DL_CORE_ROOT_PATH / task_folder),
        ("baseline", BASELINE_ROOT_PATH / task_folder),
    ]

    for label, root in direct_roots:
        if root.exists():
            bundle = build_source_bundle(label=label, root=root)
            if bundle is not None:
                discovered.append(bundle)
        else:
            missing.append(root)

    live_prefix_matches = False
    if LIVE_PREFIX_ROOT_PATH.exists():
        for mode_dir in sorted(LIVE_PREFIX_ROOT_PATH.glob("mode_*")):
            prefix_root = mode_dir / task_folder / "prefix_5s"
            if not prefix_root.exists():
                continue
            live_prefix_matches = True
            bundle = build_source_bundle(label=f"live_prefix:{mode_dir.name}", root=prefix_root)
            if bundle is not None:
                discovered.append(bundle)

    if not live_prefix_matches:
        missing.append(LIVE_PREFIX_ROOT_PATH / "*" / task_folder / "prefix_5s")

    return discovered, missing


def build_source_bundle(label: str, root: Path) -> SourceBundle | None:
    """Build a source bundle from a task root or prefix root."""

    model_dirs: list[Path] = []

    if (root / "models").exists():
        model_dirs.append(root / "models")

    if has_direct_model_files(root):
        model_dirs.append(root)

    model_dirs = unique_paths(model_dirs)
    if not model_dirs and not any((root / subdir).exists() for subdir in ("metrics", "reports")):
        return None

    metadata_dirs = unique_paths([root, root / "metrics", root / "reports", *model_dirs])
    feature_channels, normalization_params = resolve_bundle_feature_channels(root, metadata_dirs)
    model_weights = resolve_bundle_weights(metadata_dirs)
    return SourceBundle(
        label=label,
        root=root,
        model_dirs=model_dirs,
        metadata_dirs=metadata_dirs,
        feature_channels=feature_channels,
        normalization_params=normalization_params,
        model_weights=model_weights,
    )


def has_direct_model_files(directory: Path) -> bool:
    """Return whether a directory directly contains model artifact files."""

    if not directory.exists() or not directory.is_dir():
        return False
    return any(directory.glob("*.pt")) or any(
        path.is_file()
        for path in directory.glob("*.joblib")
        if path.name not in SKIP_JOBLIB_FILENAMES
    )


def unique_paths(paths: list[Path]) -> list[Path]:
    """Return unique existing paths in the order they were discovered."""

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path in seen or not path.exists():
            continue
        unique.append(path)
        seen.add(path)
    return unique


def iter_model_files(model_dir: Path) -> list[Path]:
    """Return the preferred model artifact files from one model directory."""

    joblib_files = sorted(
        path for path in model_dir.glob("*.joblib") if path.is_file() and path.name not in SKIP_JOBLIB_FILENAMES
    )
    pt_files = sorted(path for path in model_dir.glob("*.pt") if path.is_file())
    preferred_pt_files = [path for path in pt_files if path.stem.lower().startswith("model")]

    return [*joblib_files, *(preferred_pt_files or pt_files)]


def find_metadata_path(metadata_dirs: list[Path], filename: str) -> Path | None:
    """Find the first matching metadata file across the bundle's metadata directories."""

    for directory in metadata_dirs:
        candidate = directory / filename
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def infer_model_source_name(model_path: Path, bundle: SourceBundle) -> str:
    """Infer the model name associated with one copied artifact."""

    stem_lower = model_path.stem.lower()
    if "cnnlstm" in stem_lower:
        return "cnnlstm"
    if "1dcnn" in stem_lower:
        return "1dcnn"
    if model_path.suffix == ".joblib":
        return model_path.stem

    for summary_name in ("prefix_summary.json", "task_summary.json"):
        summary_path = find_metadata_path(bundle.metadata_dirs, summary_name)
        payload = read_json(summary_path) if summary_path else None
        if isinstance(payload, dict):
            chosen_model_name = payload.get("chosen_model_name")
            if chosen_model_name:
                return str(chosen_model_name)

    return model_path.stem


def build_model_manifest_entry(model_path: Path, bundle: SourceBundle) -> dict[str, object]:
    """Build the local model-manifest entry for one copied artifact."""

    source_name = infer_model_source_name(model_path, bundle)
    base_name = canonical_model_name(source_name)
    model_id = build_model_identifier(base_name, bundle.feature_channels, model_path)

    weight = None
    for alias in (source_name, base_name, model_path.stem, model_id, model_path.name):
        if alias in bundle.model_weights and isinstance(bundle.model_weights[alias], (int, float)):
            weight = float(bundle.model_weights[alias])
            break

    entry: dict[str, object] = {
        "model_id": model_id,
        "base_name": base_name,
        "source_bundle": bundle.label,
        "source_path": str(model_path),
        "feature_channels": list(bundle.feature_channels),
    }
    if weight is not None:
        entry["weight"] = weight
    if bundle.normalization_params:
        entry["normalization_params"] = bundle.normalization_params
    return entry


def write_generated_json(
    target_path: Path,
    payload: dict,
    overwrite: bool,
) -> bool:
    """Write one generated JSON helper file."""

    if target_path.exists() and not overwrite:
        logger.info("Keeping existing generated file: %s", target_path)
        return False

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Wrote %s", target_path)
    return True


def copy_task(task_name: str, overwrite: bool) -> TaskCopyResult:
    """Copy all model artifacts for one task into the local app folder."""

    task_spec = TASK_SPECS[task_name]
    target_dir: Path = task_spec["target_dir"]

    result = TaskCopyResult(task_name=task_name, target_dir=target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Preparing %s models in %s", task_name, target_dir)

    source_bundles, missing_sources = discover_task_bundles(task_name)
    result.missing_sources.extend(missing_sources)
    result.discovered_sources.extend(bundle.root for bundle in source_bundles)

    copied_names: set[str] = set()
    generated_weights: dict[str, float] = {}
    model_manifest: dict[str, dict[str, object]] = {}

    for bundle in source_bundles:
        logger.info("Scanning %s source bundle: %s", bundle.label, bundle.root)

        for model_dir in bundle.model_dirs:
            for model_path in iter_model_files(model_dir):
                if model_path.name in copied_names:
                    logger.info(
                        "Skipping lower-priority duplicate artifact %s from %s",
                        model_path.name,
                        bundle.root,
                    )
                    continue

                target_path = target_dir / model_path.name
                changed = copy_file(model_path, target_path, overwrite=overwrite)
                if changed:
                    result.copied_files.append(target_path)
                else:
                    result.skipped_files.append(target_path)
                copied_names.add(model_path.name)
                manifest_entry = build_model_manifest_entry(model_path, bundle)
                model_manifest[target_path.name] = manifest_entry

                entry_weight = manifest_entry.get("weight")
                if isinstance(entry_weight, (int, float)):
                    generated_weights[target_path.name] = float(entry_weight)
                    generated_weights[str(manifest_entry["model_id"])] = float(entry_weight)
                    generated_weights[str(manifest_entry["base_name"])] = float(entry_weight)

        for metadata_name in METADATA_FILENAMES:
            if metadata_name in copied_names:
                continue

            metadata_path = find_metadata_path(bundle.metadata_dirs, metadata_name)
            if metadata_path is None:
                continue

            target_path = target_dir / metadata_name
            changed = copy_file(metadata_path, target_path, overwrite=overwrite)
            if changed:
                result.copied_files.append(target_path)
            else:
                result.skipped_files.append(target_path)
            copied_names.add(metadata_name)

    if model_manifest:
        manifest_path = target_dir / MODEL_MANIFEST_FILENAME
        changed = write_generated_json(manifest_path, model_manifest, overwrite=overwrite)
        if changed:
            result.copied_files.append(manifest_path)
        else:
            result.skipped_files.append(manifest_path)

    if generated_weights:
        weights_payload = {
            "model_weights": generated_weights,
            "task_name": task_name,
        }
        weights_path = target_dir / GENERATED_WEIGHTS_FILENAME
        changed = write_generated_json(weights_path, weights_payload, overwrite=overwrite)
        if changed:
            result.copied_files.append(weights_path)
        else:
            result.skipped_files.append(weights_path)

    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Copy trained thesis model files into the app's local models folder."
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Keep existing local files instead of replacing them.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show extra logging while copying files.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the model copy helper and return an exit status."""

    args = parse_args()
    setup_console_logging(verbose=args.verbose)
    ensure_runtime_directories()

    overwrite = not args.no_overwrite
    logger.info("Local models directory: %s", LOCAL_MODELS_DIR_PATH)

    results = [copy_task(task_name, overwrite=overwrite) for task_name in TASK_SPECS]

    total_copied = sum(len(result.copied_files) for result in results)
    total_skipped = sum(len(result.skipped_files) for result in results)

    logger.info("Model copy finished.")
    logger.info("Copied files: %d", total_copied)
    logger.info("Skipped existing files: %d", total_skipped)

    for result in results:
        logger.info(
            "%s -> %s | copied=%d skipped=%d sources=%d",
            result.task_name,
            result.target_dir,
            len(result.copied_files),
            len(result.skipped_files),
            len(result.discovered_sources),
        )

    if total_copied == 0 and total_skipped == 0:
        logger.error("No model files were found in the configured thesis source folders.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
