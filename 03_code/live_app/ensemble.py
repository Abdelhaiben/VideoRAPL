"""Flexible model discovery, loading, and ensemble inference."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    BASELINE_ROOT_PATH,
    CONFIDENCE_THRESHOLD,
    DEFAULT_INCLUDE_POWER_ONLY_MODELS,
    DL_CORE_ROOT_PATH,
    FEATURE_CHANNELS,
    LIVE_PREFIX_ROOT_PATH,
    LOCAL_MODELS_DIR_PATH,
    RESOLUTION_CLASSES,
    WINDOW_SIZE_SAMPLES,
    WORKLOAD_CLASSES,
)

logger = logging.getLogger(__name__)

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - handled gracefully at runtime.
    torch = None
    nn = None


DISPLAY_NAMES = {
    "ffmpeg_decode": "FFmpeg Decode",
    "ffmpeg_encode": "FFmpeg Encode",
    "ffmpeg_transcode": "FFmpeg Transcode",
    "vlc_playback": "VLC",
    "youtube_video": "YouTube",
    "twitch_stream": "Twitch Stream",
    "tiktok_video": "TikTok Video",
    "browser": "Browser",
    "idle": "Idle",
    "vpn_on": "VPN Idle",
    "uncertain": "Uncertain",
}

MODEL_DISPLAY_NAMES = {
    "cnn_lstm": "CNN-LSTM",
    "cnn_lstm_attacker4": "CNN-LSTM (Power-only)",
    "cnn_lstm_full7": "CNN-LSTM",
    "cnn_1d": "1D-CNN",
    "cnn_1d_attacker4": "1D-CNN (Power-only)",
    "cnn_1d_full7": "1D-CNN",
    "rf_workload": "RF",
    "random_forest": "RF",
    "gradient_boosting": "Gradient Boosting",
    "logistic_regression": "Logistic Regression",
    "xgboost": "XGBoost",
}

SKIP_JOBLIB_FILES = {"scaler.joblib", "label_encoder.joblib"}
POWER_ONLY_CHANNELS = FEATURE_CHANNELS[:4]
MODEL_MANIFEST_FILENAME = "model_manifest.json"

CHANNEL_FEATURES = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "p10",
    "p90",
    "iqr",
    "slope",
    "last_minus_first",
    "mean_abs_diff",
]

RATIO_FEATURES = [
    "mean_core_to_pkg_ratio",
    "std_core_to_pkg_ratio",
    "mean_uncore_to_pkg_ratio",
    "std_uncore_to_pkg_ratio",
    "mean_dram_to_pkg_ratio",
    "std_dram_to_pkg_ratio",
]

RATIO_EPSILON = 1e-6

WORKLOAD_LABEL_ALIASES = {
    "browser_open": "browser",
    "firefox_open": "browser",
    "tiktok_stream": "tiktok_video",
}


if torch is not None:

    class Torch1DCNN(nn.Module):
        """Exact PyTorch 1D-CNN architecture used by the thesis training scripts."""

        def __init__(self, input_shape: tuple[int, int], num_classes: int) -> None:
            super().__init__()
            _, n_channels = input_shape
            self.feature_extractor = nn.Sequential(
                nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.30),
                nn.Linear(64, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.transpose(1, 2)
            x = self.feature_extractor(x)
            return self.classifier(x)


    class TorchCNNLSTM(nn.Module):
        """Exact PyTorch CNN-LSTM architecture used by the thesis training scripts."""

        def __init__(self, input_shape: tuple[int, int], num_classes: int) -> None:
            super().__init__()
            _, n_channels = input_shape
            self.conv_block = nn.Sequential(
                nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            )
            self.lstm = nn.LSTM(
                input_size=64,
                hidden_size=64,
                batch_first=True,
                bidirectional=True,
            )
            self.classifier = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.35),
                nn.Linear(64, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.transpose(1, 2)
            x = self.conv_block(x)
            x = x.transpose(1, 2)
            x, _ = self.lstm(x)
            x = x[:, -1, :]
            return self.classifier(x)


@dataclass
class LoadedModel:
    """A single loaded inference model and its metadata."""

    name: str
    base_name: str
    path: Path
    model_type: str
    model: Any
    class_labels: list[str]
    weight: float = 1.0
    feature_channels: list[str] = field(default_factory=list)
    normalization_params: dict[str, Any] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)


@dataclass
class TaskBundle:
    """Resources loaded for a single prediction task."""

    task_name: str
    expected_classes: list[str]
    models: list[LoadedModel] = field(default_factory=list)
    scaler: Any | None = None
    label_encoder: Any | None = None
    class_mapping: dict[int, str] = field(default_factory=dict)
    normalization_params: dict[str, Any] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    model_manifest: dict[str, dict[str, Any]] = field(default_factory=dict)
    default_weight: float = 1.0
    source_root: Path | None = None


class EnsemblePredictor:
    """Load thesis models from disk and perform weighted soft-voting inference."""

    def __init__(self, include_power_only_models: bool = DEFAULT_INCLUDE_POWER_ONLY_MODELS) -> None:
        self.include_power_only_models = bool(include_power_only_models)
        self._warned_missing_scalers: set[str] = set()
        self.workload_bundle = self._load_workload_bundle()
        self.resolution_bundles = {
            "youtube": self._load_resolution_bundle(
                task_name="youtube_resolution",
                search_roots=self._task_search_roots("youtube_resolution"),
            ),
            "vlc": self._load_resolution_bundle(
                task_name="vlc_resolution",
                search_roots=self._task_search_roots("vlc_resolution"),
            ),
        }

    @property
    def has_workload_models(self) -> bool:
        """Return whether at least one workload model is available."""

        return bool(self._active_models(self.workload_bundle))

    def get_loaded_model_names(self) -> list[str]:
        """Return the workload model names used by the ensemble."""

        return [model.name for model in self._active_models(self.workload_bundle)]

    def get_loaded_model_display_names(self) -> list[str]:
        """Return user-friendly workload model names for display."""

        return [self._friendly_model_name(name) for name in self.get_loaded_model_names()]

    def set_include_power_only_models(self, include_power_only_models: bool) -> None:
        """Enable or disable the power-only attacker4 auxiliary models."""

        self.include_power_only_models = bool(include_power_only_models)

    def normalize_window(self, window: np.ndarray, task_name: str = "workload") -> np.ndarray:
        """Apply the default saved scaler or normalization parameters for one task."""

        array = np.asarray(window, dtype=np.float32)
        bundle = self._bundle_for_task(task_name)
        if bundle is None:
            return array

        feature_channels = self._bundle_feature_channels(bundle)
        selected = self._select_window_channels(array, feature_channels)

        if bundle.scaler is None and bundle.normalization_params:
            normalized = self._apply_normalization_params(
                selected,
                bundle.normalization_params,
                feature_channels=feature_channels,
            )
            if normalized is not None:
                return normalized

        if bundle.scaler is None:
            if task_name not in self._warned_missing_scalers:
                logger.warning("No scaler found for task '%s'; using raw window values.", task_name)
                self._warned_missing_scalers.add(task_name)
            return selected

        scaler = bundle.scaler

        try:
            mean = np.asarray(getattr(scaler, "mean_", []), dtype=np.float32)
            scale = np.asarray(getattr(scaler, "scale_", []), dtype=np.float32)

            if mean.size == selected.shape[1] and scale.size == selected.shape[1]:
                safe_scale = np.where(scale == 0, 1.0, scale)
                return ((selected - mean) / safe_scale).astype(np.float32)

            transformed = scaler.transform(selected.reshape(1, -1))
            transformed_array = np.asarray(transformed, dtype=np.float32)
            if transformed_array.ndim == 2 and transformed_array.shape[1] == selected.size:
                return transformed_array.reshape(selected.shape)
            if transformed_array.ndim == 2 and transformed_array.shape[1] == selected.shape[1]:
                return transformed_array
        except Exception as exc:
            logger.warning("Failed to normalize window for task '%s': %s", task_name, exc)

        return selected

    def predict(self, window_raw: np.ndarray) -> tuple[str, float, dict]:
        """
        window_raw: shape (50, 7) raw numpy array in FEATURE_CHANNELS order
        Returns: (predicted_label, confidence, {label: probability})
        """

        if not self._active_models(self.workload_bundle):
            raise RuntimeError("No trained models found. Please copy model files to the models/ directory.")

        ensemble_probs, total_weight = self._collect_task_probabilities(
            bundle=self.workload_bundle,
            window=window_raw,
        )

        if total_weight <= 0:
            logger.error("All workload models failed inference for the current window.")
            return "uncertain", 0.0, {label: 0.0 for label in WORKLOAD_CLASSES}

        averaged_probs = ensemble_probs / total_weight
        best_index = int(np.argmax(averaged_probs))
        confidence = float(averaged_probs[best_index])
        predicted_label = WORKLOAD_CLASSES[best_index]

        if confidence < CONFIDENCE_THRESHOLD:
            predicted_label = "uncertain"

        all_probs = {
            label: float(averaged_probs[index])
            for index, label in enumerate(WORKLOAD_CLASSES)
        }
        return predicted_label, confidence, all_probs

    def predict_resolution(self, window_raw: np.ndarray, workload_type: str) -> str | None:
        """
        Run resolution sub-model if available for the given workload type.
        workload_type: 'youtube' or 'vlc'
        Returns resolution string or None if unavailable.
        """

        bundle = self.resolution_bundles.get(workload_type)
        if bundle is None or not self._active_models(bundle):
            return None

        ensemble_probs, total_weight = self._collect_task_probabilities(bundle=bundle, window=window_raw)
        if total_weight <= 0:
            return None

        averaged_probs = ensemble_probs / total_weight
        best_index = int(np.argmax(averaged_probs))
        confidence = float(averaged_probs[best_index])
        if confidence < CONFIDENCE_THRESHOLD:
            return None
        return RESOLUTION_CLASSES[best_index]

    def get_display_label(self, workload_label: str, resolution: str | None) -> str:
        """
        Combine workload and resolution into display string.
        Examples:
          'youtube_video' + '1080p' -> 'YouTube 1080p'
          'vlc_playback'  + '720p'  -> 'VLC 720p'
          'twitch_stream' + None    -> 'Twitch'
          'idle'          + None    -> 'Idle'
        """

        base_label = DISPLAY_NAMES.get(workload_label, workload_label.replace("_", " ").title())
        if workload_label in {"youtube_video", "vlc_playback"} and resolution:
            return f"{base_label} {resolution}"
        return base_label

    def _bundle_for_task(self, task_name: str) -> TaskBundle | None:
        """Resolve a task name to its loaded bundle."""

        if task_name == "workload":
            return self.workload_bundle
        for workload_type, bundle in self.resolution_bundles.items():
            if bundle.task_name == task_name or workload_type == task_name:
                return bundle
        return None

    def _load_workload_bundle(self) -> TaskBundle:
        """Load workload-classification models and metadata from the search roots."""

        return self._load_task_bundle(
            task_name="workload",
            expected_classes=WORKLOAD_CLASSES,
            search_roots=self._task_search_roots("workload"),
        )

    def _load_resolution_bundle(self, task_name: str, search_roots: list[Path]) -> TaskBundle:
        """Load optional resolution sub-models for YouTube or VLC."""

        return self._load_task_bundle(
            task_name=task_name,
            expected_classes=RESOLUTION_CLASSES,
            search_roots=search_roots,
        )

    def _load_task_bundle(
        self,
        task_name: str,
        expected_classes: list[str],
        search_roots: list[Path],
    ) -> TaskBundle:
        """Search task roots in order and load whatever usable resources are present."""

        bundle = TaskBundle(task_name=task_name, expected_classes=expected_classes)
        found_primary_models = False

        for root in search_roots:
            if not root.exists():
                logger.info("Model search root missing for %s: %s", task_name, root)
                continue

            logger.info("Inspecting %s model root: %s", task_name, root)
            model_roots = self._resolve_model_roots(root)
            metadata_roots = self._resolve_metadata_roots(root, model_roots)

            if bundle.scaler is None:
                scaler_path = self._find_first_existing_file(metadata_roots, ("scaler.joblib",))
                if scaler_path is not None:
                    bundle.scaler = self._safe_joblib_load(scaler_path)
                    if bundle.scaler is not None:
                        logger.info("Loaded scaler for %s from %s", task_name, scaler_path)

            if bundle.label_encoder is None:
                label_encoder_path = self._find_first_existing_file(metadata_roots, ("label_encoder.joblib",))
                if label_encoder_path is not None:
                    bundle.label_encoder = self._safe_joblib_load(label_encoder_path)
                    if bundle.label_encoder is not None:
                        logger.info("Loaded label encoder for %s from %s", task_name, label_encoder_path)

            mapping_payload, mapping_path = self._read_first_json(metadata_roots, ("class_mapping.json",))
            task_summary_payload, task_summary_path = self._read_first_json(metadata_roots, ("task_summary.json",))
            prefix_summary_payload, prefix_summary_path = self._read_first_json(metadata_roots, ("prefix_summary.json",))
            normalization_payload, normalization_path = self._read_first_json(
                metadata_roots,
                ("normalization_params.json",),
            )
            manifest_payload, manifest_path = self._read_first_json(metadata_roots, (MODEL_MANIFEST_FILENAME,))

            if mapping_payload and not bundle.class_mapping:
                bundle.class_mapping = self._extract_class_mapping(mapping_payload)
                if bundle.class_mapping:
                    logger.info("Loaded class mapping for %s from %s", task_name, mapping_path)

            if not bundle.class_mapping and task_summary_payload:
                bundle.class_mapping = self._extract_class_mapping(task_summary_payload)
                if bundle.class_mapping:
                    logger.info("Derived class mapping for %s from %s", task_name, task_summary_path)

            if normalization_payload and not bundle.normalization_params:
                bundle.normalization_params = normalization_payload
                logger.info("Loaded normalization parameters for %s from %s", task_name, normalization_path)

            if isinstance(manifest_payload, dict):
                bundle.model_manifest.update(
                    {str(key): value for key, value in manifest_payload.items() if isinstance(value, dict)}
                )
                logger.info("Loaded model manifest for %s from %s", task_name, manifest_path)

            weights_payload, weights_path = self._read_first_json(metadata_roots, ("weights.json",))
            for payload, payload_path in (
                (mapping_payload, mapping_path),
                (weights_payload, weights_path),
                (task_summary_payload, task_summary_path),
                (prefix_summary_payload, prefix_summary_path),
            ):
                if payload:
                    weights_map, default_weight = self._extract_weights(payload)
                    bundle.weights.update({k: float(v) for k, v in weights_map.items()})
                    if default_weight is not None:
                        bundle.default_weight = float(default_weight)
                    logger.debug("Merged weight metadata for %s from %s", task_name, payload_path)

            if found_primary_models:
                continue

            for model_root in model_roots:
                model_paths = self._iter_model_paths(model_root)
                if not model_paths:
                    continue

                for model_path in model_paths:
                    if any(existing.path == model_path for existing in bundle.models):
                        continue

                    loaded_model = self._load_single_model(bundle=bundle, model_path=model_path)
                    if loaded_model is not None:
                        bundle.models.append(loaded_model)

            if bundle.models:
                found_primary_models = True
                bundle.source_root = root
                logger.info(
                    "Loaded %d model(s) for task %s from %s",
                    len(bundle.models),
                    task_name,
                    root,
                )

        if not bundle.models:
            logger.warning("No usable models found for task %s.", task_name)
        return bundle

    def _load_single_model(self, bundle: TaskBundle, model_path: Path) -> LoadedModel | None:
        """Load a single PyTorch or sklearn model file."""

        if model_path.suffix == ".pt":
            return self._load_torch_model(bundle=bundle, model_path=model_path)
        if model_path.suffix == ".joblib":
            return self._load_joblib_model(bundle=bundle, model_path=model_path)
        return None

    def _load_torch_model(self, bundle: TaskBundle, model_path: Path) -> LoadedModel | None:
        """Load a PyTorch checkpoint or serialized module from disk."""

        if torch is None:
            logger.warning("Skipping %s because torch is not installed.", model_path)
            return None

        try:
            payload = torch.load(model_path, map_location="cpu")
        except Exception as exc:
            logger.warning("Unable to load PyTorch model %s: %s", model_path, exc)
            return None

        manifest_entry = self._manifest_entry(bundle, model_path)
        checkpoint_model_name = model_path.stem
        feature_channels = self._resolve_model_feature_channels(bundle, model_path)
        normalization_params = self._resolve_model_normalization(bundle, model_path, feature_channels)

        if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
            checkpoint_model_name = str(payload.get("model_name") or checkpoint_model_name)
            state_dict = payload["state_dict"]
            model = self._build_torch_model_from_state_dict(state_dict)
            if model is None:
                logger.warning("Skipping unsupported PyTorch payload in %s", model_path)
                return None

            try:
                model.load_state_dict(state_dict, strict=True)
            except Exception as exc:
                logger.warning("Unable to restore state dict from %s: %s", model_path, exc)
                return None

            inferred_channels = self._infer_torch_feature_channels(state_dict)
            if inferred_channels:
                feature_channels = self._resolve_model_feature_channels(
                    bundle,
                    model_path,
                    inferred_channel_count=inferred_channels,
                )
                normalization_params = self._resolve_model_normalization(bundle, model_path, feature_channels)
        elif hasattr(payload, "eval"):
            model = payload
        else:
            logger.warning("Skipping unsupported PyTorch payload in %s", model_path)
            return None

        model.eval()
        base_name = self._canonical_model_name(checkpoint_model_name)
        model_name = self._build_model_identifier(base_name, feature_channels, model_path)
        class_labels = self._resolve_class_labels(bundle=bundle)
        weight = self._resolve_model_weight(
            bundle=bundle,
            model_path=model_path,
            model_name=model_name,
            base_name=base_name,
            manifest_entry=manifest_entry,
        )

        logger.info(
            "Loaded torch model '%s' for task %s from %s",
            model_name,
            bundle.task_name,
            model_path,
        )

        return LoadedModel(
            name=model_name,
            base_name=base_name,
            path=model_path,
            model_type="torch",
            model=model,
            class_labels=class_labels,
            weight=weight,
            feature_channels=feature_channels,
            normalization_params=normalization_params,
        )

    def _load_joblib_model(self, bundle: TaskBundle, model_path: Path) -> LoadedModel | None:
        """Load a sklearn model or wrapped estimator from a joblib file."""

        payload = self._safe_joblib_load(model_path)
        if payload is None:
            return None

        manifest_entry = self._manifest_entry(bundle, model_path)
        estimator = payload
        class_labels = self._resolve_class_labels(bundle=bundle)
        feature_columns: list[str] = []
        model_name_source = model_path.stem

        if isinstance(payload, dict):
            estimator = payload.get("estimator")
            if estimator is None:
                logger.warning("Joblib payload in %s does not contain an estimator.", model_path)
                return None

            model_name_source = str(payload.get("model_name") or model_name_source)
            feature_columns = [str(item) for item in payload.get("feature_columns", []) if item]
            payload_class_names = payload.get("class_names")
            if isinstance(payload_class_names, list) and payload_class_names:
                class_labels = [str(label) for label in payload_class_names]

        base_name = self._canonical_model_name(model_name_source)
        feature_channels = self._resolve_joblib_feature_channels(
            bundle=bundle,
            model_path=model_path,
            feature_columns=feature_columns,
        )
        model_name = self._build_model_identifier(base_name, feature_channels, model_path)
        weight = self._resolve_model_weight(
            bundle=bundle,
            model_path=model_path,
            model_name=model_name,
            base_name=base_name,
            manifest_entry=manifest_entry,
        )

        logger.info(
            "Loaded sklearn model '%s' for task %s from %s",
            model_name,
            bundle.task_name,
            model_path,
        )

        return LoadedModel(
            name=model_name,
            base_name=base_name,
            path=model_path,
            model_type="sklearn",
            model=estimator,
            class_labels=class_labels,
            weight=weight,
            feature_channels=feature_channels,
            feature_columns=feature_columns,
        )

    def _resolve_class_labels(self, bundle: TaskBundle) -> list[str]:
        """Determine class order from the label encoder, mapping, or expected defaults."""

        if bundle.label_encoder is not None and hasattr(bundle.label_encoder, "classes_"):
            return [str(label) for label in bundle.label_encoder.classes_]

        if bundle.class_mapping:
            return [bundle.class_mapping[index] for index in sorted(bundle.class_mapping)]

        return list(bundle.expected_classes)

    def _resolve_model_weight(
        self,
        bundle: TaskBundle,
        model_path: Path,
        model_name: str,
        base_name: str,
        manifest_entry: dict[str, Any] | None = None,
    ) -> float:
        """Resolve a model's voting weight from metadata, defaulting to equal weights."""

        if manifest_entry and isinstance(manifest_entry.get("weight"), (int, float)):
            return float(manifest_entry["weight"])

        aliases = {
            model_path.name,
            model_path.stem,
            model_name,
            base_name,
            self._canonical_model_name(model_path.stem),
        }
        for alias in list(aliases):
            aliases.add(alias.lower())

        for alias in aliases:
            if alias in bundle.weights:
                return float(bundle.weights[alias])
            canonical_alias = self._canonical_model_name(str(alias))
            if canonical_alias in bundle.weights:
                return float(bundle.weights[canonical_alias])
        return float(bundle.default_weight or 1.0)

    def _collect_task_probabilities(self, bundle: TaskBundle, window: np.ndarray) -> tuple[np.ndarray, float]:
        """Run all models for a task and accumulate weighted probability vectors."""

        total_probs = np.zeros(len(bundle.expected_classes), dtype=np.float64)
        total_weight = 0.0

        for loaded_model in self._active_models(bundle):
            try:
                raw_probs = self._predict_single_model(loaded_model, window)
            except Exception as exc:
                logger.exception(
                    "Inference failed for model %s (%s): %s",
                    loaded_model.name,
                    loaded_model.path,
                    exc,
                )
                continue

            aligned_probs = self._align_probabilities(
                probs=raw_probs,
                source_labels=loaded_model.class_labels,
                target_labels=bundle.expected_classes,
                task_name=bundle.task_name,
            )
            if not np.any(aligned_probs):
                logger.warning("Model %s produced no alignable probabilities.", loaded_model.name)
                continue

            total_probs += aligned_probs * loaded_model.weight
            total_weight += loaded_model.weight

        return total_probs, total_weight

    def _active_models(self, bundle: TaskBundle) -> list[LoadedModel]:
        """Return the currently enabled models for one task bundle."""

        if self.include_power_only_models:
            return list(bundle.models)
        return [model for model in bundle.models if not self._is_power_only_model(model)]

    def _is_power_only_model(self, loaded_model: LoadedModel) -> bool:
        """Return whether a model uses only the four RAPL power channels."""

        return len(loaded_model.feature_channels) == len(POWER_ONLY_CHANNELS)

    def _predict_single_model(self, loaded_model: LoadedModel, window: np.ndarray) -> np.ndarray:
        """Run inference for a single model and return a 1D probability vector."""

        raw_array = np.asarray(window, dtype=np.float32)
        if raw_array.ndim != 2:
            raise ValueError(f"Expected a 2D window array, received shape {raw_array.shape}.")

        if loaded_model.model_type == "torch":
            if torch is None:
                raise RuntimeError("PyTorch is not installed.")

            prepared = self._prepare_torch_window(raw_array, loaded_model)
            tensor = torch.from_numpy(prepared).reshape(1, WINDOW_SIZE_SAMPLES, prepared.shape[1]).float()
            with torch.no_grad():
                output = loaded_model.model(tensor)

            if isinstance(output, (tuple, list)):
                output = output[0]
            if not torch.is_tensor(output):
                output = torch.as_tensor(output, dtype=torch.float32)

            output = output.detach().cpu().float()
            if output.ndim == 1:
                output = output.unsqueeze(0)

            sums_to_one = torch.allclose(
                output.sum(dim=1),
                torch.ones(output.shape[0]),
                atol=1e-3,
                rtol=1e-3,
            )
            if torch.any(output < 0) or not sums_to_one:
                output = torch.softmax(output, dim=1)

            return output.numpy()[0]

        features = self._build_sklearn_features(raw_array, loaded_model)
        probabilities = loaded_model.model.predict_proba(features)
        probs_array = np.asarray(probabilities, dtype=np.float64)
        if probs_array.ndim == 2:
            return probs_array[0]
        return probs_array

    def _prepare_torch_window(self, raw_window: np.ndarray, loaded_model: LoadedModel) -> np.ndarray:
        """Select channels and apply the model-specific normalization when available."""

        selected = self._select_window_channels(raw_window, loaded_model.feature_channels)
        normalized = self._apply_normalization_params(
            selected,
            loaded_model.normalization_params,
            feature_channels=loaded_model.feature_channels,
        )
        if normalized is not None:
            return normalized
        return selected.astype(np.float32)

    def _build_sklearn_features(self, raw_window: np.ndarray, loaded_model: LoadedModel) -> np.ndarray:
        """Create the engineered tabular features expected by sklearn baseline models."""

        selected = self._select_window_channels(raw_window, loaded_model.feature_channels)
        feature_map = self._compute_window_feature_map(selected, loaded_model.feature_channels)

        if loaded_model.feature_columns:
            feature_vector = np.asarray(
                [feature_map.get(column_name, 0.0) for column_name in loaded_model.feature_columns],
                dtype=np.float64,
            ).reshape(1, -1)
            return pd.DataFrame(feature_vector, columns=loaded_model.feature_columns)

        estimator = loaded_model.model
        expected_feature_count = getattr(estimator, "n_features_in_", None)
        flattened = selected.astype(np.float64).reshape(1, -1)
        if expected_feature_count == flattened.shape[1]:
            return flattened

        ordered_feature_names = self._default_feature_columns(loaded_model.feature_channels)
        feature_vector = np.asarray(
            [feature_map.get(column_name, 0.0) for column_name in ordered_feature_names],
            dtype=np.float64,
        ).reshape(1, -1)
        return pd.DataFrame(feature_vector, columns=ordered_feature_names)

    def _align_probabilities(
        self,
        probs: np.ndarray,
        source_labels: list[str],
        target_labels: list[str],
        task_name: str,
    ) -> np.ndarray:
        """Align a model's probability vector onto the shared task label order."""

        probs_array = np.asarray(probs, dtype=np.float64).flatten()
        aligned = np.zeros(len(target_labels), dtype=np.float64)
        target_index = {label: index for index, label in enumerate(target_labels)}

        labels = list(source_labels)
        if len(labels) != len(probs_array):
            if len(probs_array) == len(target_labels):
                labels = list(target_labels)
            else:
                labels = list(target_labels[: len(probs_array)])

        for label, probability in zip(labels, probs_array):
            mapped_label = self._map_source_label_to_target(str(label), target_labels=target_labels, task_name=task_name)
            if mapped_label is None:
                continue
            aligned[target_index[mapped_label]] += float(probability)

        total = aligned.sum()
        if total > 0:
            aligned /= total
        return aligned

    def _map_source_label_to_target(self, label: str, target_labels: list[str], task_name: str) -> str | None:
        """Map source-model labels onto the app's public label set."""

        normalized = label.strip().lower()
        if normalized in target_labels:
            return normalized

        if task_name == "workload":
            if normalized.startswith("decode_"):
                return "ffmpeg_decode"
            if normalized.startswith("encode_"):
                return "ffmpeg_encode"
            if normalized.startswith("transcode_"):
                return "ffmpeg_transcode"
            if normalized in WORKLOAD_LABEL_ALIASES:
                return WORKLOAD_LABEL_ALIASES[normalized]

        return normalized if normalized in target_labels else None

    def _bundle_feature_channels(self, bundle: TaskBundle) -> list[str]:
        """Return the bundle's default channel order."""

        channels = bundle.normalization_params.get("channels")
        if isinstance(channels, list) and channels:
            return [str(channel) for channel in channels]
        return list(FEATURE_CHANNELS)

    def _resolve_joblib_feature_channels(
        self,
        bundle: TaskBundle,
        model_path: Path,
        feature_columns: list[str],
    ) -> list[str]:
        """Resolve the raw input channels required for a sklearn model."""

        manifest_entry = self._manifest_entry(bundle, model_path)
        manifest_channels = manifest_entry.get("feature_channels") if manifest_entry else None
        if isinstance(manifest_channels, list) and manifest_channels:
            return [str(channel) for channel in manifest_channels]

        inferred_channels = self._infer_feature_channels_from_feature_columns(feature_columns)
        if inferred_channels:
            return inferred_channels

        return self._bundle_feature_channels(bundle)

    def _resolve_model_feature_channels(
        self,
        bundle: TaskBundle,
        model_path: Path,
        inferred_channel_count: int | None = None,
    ) -> list[str]:
        """Resolve the raw input channel order expected by a model."""

        manifest_entry = self._manifest_entry(bundle, model_path)
        manifest_channels = manifest_entry.get("feature_channels") if manifest_entry else None
        if isinstance(manifest_channels, list) and manifest_channels:
            return [str(channel) for channel in manifest_channels]

        if inferred_channel_count == len(POWER_ONLY_CHANNELS):
            return list(POWER_ONLY_CHANNELS)
        if inferred_channel_count == len(FEATURE_CHANNELS):
            return list(FEATURE_CHANNELS)

        bundle_channels = self._bundle_feature_channels(bundle)
        if inferred_channel_count == len(bundle_channels):
            return bundle_channels

        return bundle_channels

    def _resolve_model_normalization(
        self,
        bundle: TaskBundle,
        model_path: Path,
        feature_channels: list[str],
    ) -> dict[str, Any]:
        """Resolve the appropriate normalization parameters for one model."""

        manifest_entry = self._manifest_entry(bundle, model_path)
        manifest_normalization = manifest_entry.get("normalization_params") if manifest_entry else None
        if isinstance(manifest_normalization, dict):
            return manifest_normalization

        bundle_channels = bundle.normalization_params.get("channels")
        if isinstance(bundle_channels, list) and [str(item) for item in bundle_channels] == feature_channels:
            return bundle.normalization_params

        return {}

    def _manifest_entry(self, bundle: TaskBundle, model_path: Path) -> dict[str, Any]:
        """Return the manifest entry for one local model file, if present."""

        for key in (model_path.name, model_path.stem, self._canonical_model_name(model_path.stem)):
            value = bundle.model_manifest.get(key)
            if isinstance(value, dict):
                return value
        return {}

    def _select_window_channels(self, window: np.ndarray, feature_channels: list[str]) -> np.ndarray:
        """Select a subset of raw channels from the app's canonical 7-channel window."""

        array = np.asarray(window, dtype=np.float32)
        if not feature_channels:
            return array

        channel_index = {channel: index for index, channel in enumerate(FEATURE_CHANNELS)}
        try:
            indices = [channel_index[channel] for channel in feature_channels]
        except KeyError as exc:
            raise KeyError(f"Unknown feature channel requested by a model: {exc}") from exc
        return array[:, indices]

    def _infer_feature_channels_from_feature_columns(self, feature_columns: list[str]) -> list[str]:
        """Infer which raw channels a tabular model expects from its feature names."""

        inferred: list[str] = []
        for channel in FEATURE_CHANNELS:
            prefix = f"{channel}__"
            if any(column_name.startswith(prefix) for column_name in feature_columns):
                inferred.append(channel)
        return inferred

    def _infer_torch_feature_channels(self, state_dict: dict[str, Any]) -> int | None:
        """Infer the number of raw input channels from a checkpoint state dict."""

        for key in ("feature_extractor.0.weight", "conv_block.0.weight"):
            tensor = state_dict.get(key)
            if tensor is not None and hasattr(tensor, "shape") and len(tensor.shape) >= 2:
                return int(tensor.shape[1])
        return None

    def _build_torch_model_from_state_dict(self, state_dict: dict[str, Any]) -> Any | None:
        """Construct the exact network architecture required by a checkpoint."""

        if torch is None or nn is None:
            return None

        if "feature_extractor.0.weight" in state_dict and "classifier.4.weight" in state_dict:
            input_channels = int(state_dict["feature_extractor.0.weight"].shape[1])
            num_classes = int(state_dict["classifier.4.weight"].shape[0])
            return Torch1DCNN((WINDOW_SIZE_SAMPLES, input_channels), num_classes)

        if "conv_block.0.weight" in state_dict and "classifier.3.weight" in state_dict:
            input_channels = int(state_dict["conv_block.0.weight"].shape[1])
            num_classes = int(state_dict["classifier.3.weight"].shape[0])
            return TorchCNNLSTM((WINDOW_SIZE_SAMPLES, input_channels), num_classes)

        return None

    def _compute_window_feature_map(self, window: np.ndarray, feature_channels: list[str]) -> dict[str, float]:
        """Replicate the thesis engineered-feature pipeline for sklearn baselines."""

        feature_map: dict[str, float] = {}
        x_axis = np.arange(window.shape[0], dtype=np.float64)

        for channel_index, channel_name in enumerate(feature_channels):
            values = window[:, channel_index].astype(np.float64, copy=False)
            feature_map.update(self._compute_channel_feature_block(channel_name, values, x_axis))

        if all(channel in feature_channels for channel in POWER_ONLY_CHANNELS):
            feature_map.update(self._compute_ratio_features(window, feature_channels))

        return feature_map

    def _compute_channel_feature_block(
        self,
        channel_name: str,
        values: np.ndarray,
        x_axis: np.ndarray,
    ) -> dict[str, float]:
        """Compute the thesis' deterministic engineered features for one channel."""

        p10, p25, p75, p90 = np.percentile(values, [10, 25, 75, 90])
        diffs = np.diff(values)

        return {
            f"{channel_name}__mean": float(np.mean(values)),
            f"{channel_name}__std": float(np.std(values, ddof=0)),
            f"{channel_name}__min": float(np.min(values)),
            f"{channel_name}__max": float(np.max(values)),
            f"{channel_name}__median": float(np.median(values)),
            f"{channel_name}__p10": float(p10),
            f"{channel_name}__p90": float(p90),
            f"{channel_name}__iqr": float(p75 - p25),
            f"{channel_name}__slope": self._calculate_slope(values, x_axis),
            f"{channel_name}__last_minus_first": float(values[-1] - values[0]),
            f"{channel_name}__mean_abs_diff": float(np.mean(np.abs(diffs))) if diffs.size else 0.0,
        }

    def _compute_ratio_features(self, window: np.ndarray, feature_channels: list[str]) -> dict[str, float]:
        """Compute safe power-ratio features relative to package power."""

        channel_index = {channel: index for index, channel in enumerate(feature_channels)}
        pkg = window[:, channel_index["power_pkg_W"]].astype(np.float64, copy=False)
        safe_pkg = np.where(np.abs(pkg) < RATIO_EPSILON, RATIO_EPSILON, pkg)

        core_ratio = window[:, channel_index["power_core_W"]].astype(np.float64, copy=False) / safe_pkg
        uncore_ratio = window[:, channel_index["power_uncore_W"]].astype(np.float64, copy=False) / safe_pkg
        dram_ratio = window[:, channel_index["power_dram_W"]].astype(np.float64, copy=False) / safe_pkg

        return {
            "mean_core_to_pkg_ratio": float(np.mean(core_ratio)),
            "std_core_to_pkg_ratio": float(np.std(core_ratio, ddof=0)),
            "mean_uncore_to_pkg_ratio": float(np.mean(uncore_ratio)),
            "std_uncore_to_pkg_ratio": float(np.std(uncore_ratio, ddof=0)),
            "mean_dram_to_pkg_ratio": float(np.mean(dram_ratio)),
            "std_dram_to_pkg_ratio": float(np.std(dram_ratio, ddof=0)),
        }

    def _default_feature_columns(self, feature_channels: list[str]) -> list[str]:
        """Return the fallback engineered-feature order when no wrapper metadata exists."""

        ordered_columns: list[str] = []
        for channel_name in feature_channels:
            for feature_name in CHANNEL_FEATURES:
                ordered_columns.append(f"{channel_name}__{feature_name}")
        if all(channel in feature_channels for channel in POWER_ONLY_CHANNELS):
            ordered_columns.extend(RATIO_FEATURES)
        return ordered_columns

    def _calculate_slope(self, values: np.ndarray, x_axis: np.ndarray) -> float:
        """Compute the stable linear slope used during training data generation."""

        if values.size < 2:
            return 0.0

        x = np.asarray(x_axis, dtype=np.float64)
        y = np.asarray(values, dtype=np.float64)
        if x.size != y.size or not np.isfinite(x).all():
            x = np.arange(y.size, dtype=np.float64)

        x_centered = x - x.mean()
        denominator = float(np.sum(x_centered * x_centered))
        if denominator <= 0.0:
            return 0.0

        y_centered = y - y.mean()
        return float(np.sum(x_centered * y_centered) / denominator)

    def _task_search_roots(self, task_name: str) -> list[Path]:
        """Build the ordered search roots for a task using the real thesis layout."""

        task_folder_map = {
            "workload": "task_workload_all",
            "youtube_resolution": "task_youtube_resolution",
            "vlc_resolution": "task_vlc_resolution",
        }
        task_folder = task_folder_map[task_name]
        roots = [
            LOCAL_MODELS_DIR_PATH / task_name,
            DL_CORE_ROOT_PATH / task_folder,
            BASELINE_ROOT_PATH / task_folder,
            *self._live_prefix_search_roots(task_folder),
        ]
        return self._unique_paths(roots)

    def _live_prefix_search_roots(self, task_folder: str) -> list[Path]:
        """Discover any available 5-second live-prefix bundles for a task."""

        roots: list[Path] = []
        if not LIVE_PREFIX_ROOT_PATH.exists():
            return roots

        for mode_dir in sorted(LIVE_PREFIX_ROOT_PATH.glob("mode_*")):
            prefix_root = mode_dir / task_folder / "prefix_5s"
            if prefix_root.exists():
                roots.append(prefix_root)
        return roots

    def _resolve_model_roots(self, root: Path) -> list[Path]:
        """Resolve one search root into actual directories that contain model files."""

        model_roots: list[Path] = []
        if self._has_model_files(root):
            model_roots.append(root)

        models_subdir = root / "models"
        if self._has_model_files(models_subdir):
            model_roots.append(models_subdir)

        prefix_models_subdir = root / "prefix_5s" / "models"
        if self._has_model_files(prefix_models_subdir):
            model_roots.append(prefix_models_subdir)

        return self._unique_paths(model_roots)

    def _resolve_metadata_roots(self, root: Path, model_roots: list[Path]) -> list[Path]:
        """Resolve one search root into directories that may contain metadata files."""

        return self._unique_paths([root, root / "metrics", root / "reports", *model_roots])

    def _has_model_files(self, directory: Path) -> bool:
        """Return whether a directory directly contains supported model artifact files."""

        if not directory.exists() or not directory.is_dir():
            return False
        return any(directory.glob("*.pt")) or any(
            path.is_file()
            for path in directory.glob("*.joblib")
            if path.name not in SKIP_JOBLIB_FILES
        )

    def _iter_model_paths(self, model_root: Path) -> list[Path]:
        """Return preferred model artifact paths from one directory."""

        joblib_paths = sorted(
            path for path in model_root.glob("*.joblib") if path.is_file() and path.name not in SKIP_JOBLIB_FILES
        )
        pt_paths = sorted(path for path in model_root.glob("*.pt") if path.is_file())
        preferred_pt_paths = [path for path in pt_paths if path.stem.lower().startswith("model")]
        return [*joblib_paths, *(preferred_pt_paths or pt_paths)]

    def _find_first_existing_file(self, roots: list[Path], filenames: tuple[str, ...]) -> Path | None:
        """Return the first matching file across a list of metadata directories."""

        for root in roots:
            for filename in filenames:
                candidate = root / filename
                if candidate.exists() and candidate.is_file():
                    return candidate
        return None

    def _read_first_json(self, roots: list[Path], filenames: tuple[str, ...]) -> tuple[dict | list | None, Path | None]:
        """Return the first loadable JSON payload and its source path."""

        json_path = self._find_first_existing_file(roots, filenames)
        if json_path is None:
            return None, None
        return self._read_json_if_exists(json_path), json_path

    def _apply_normalization_params(
        self,
        array: np.ndarray,
        payload: dict[str, Any],
        feature_channels: list[str],
    ) -> np.ndarray | None:
        """Apply channel-wise standardization from normalization_params.json."""

        if not isinstance(payload, dict):
            return None

        mean_by_channel = payload.get("mean_by_channel")
        std_by_channel = payload.get("std_by_channel")
        if not isinstance(mean_by_channel, dict) or not isinstance(std_by_channel, dict):
            return None

        try:
            mean = np.asarray([float(mean_by_channel[channel]) for channel in feature_channels], dtype=np.float32)
            std = np.asarray([float(std_by_channel[channel]) for channel in feature_channels], dtype=np.float32)
        except (KeyError, TypeError, ValueError):
            return None

        if mean.size != array.shape[1] or std.size != array.shape[1]:
            return None

        safe_std = np.where(std == 0, 1.0, std)
        return ((array - mean) / safe_std).astype(np.float32)

    def _unique_paths(self, paths: list[Path]) -> list[Path]:
        """Return unique paths in discovery order."""

        unique: list[Path] = []
        seen: set[Path] = set()
        for path in paths:
            if path in seen:
                continue
            unique.append(path)
            seen.add(path)
        return unique

    def _safe_joblib_load(self, path: Path) -> Any | None:
        """Load a joblib file without raising to the caller."""

        try:
            return joblib.load(path)
        except Exception as exc:
            logger.warning("Unable to load joblib file %s: %s", path, exc)
            return None

    def _read_json_if_exists(self, path: Path) -> dict | list | None:
        """Load a JSON file if present, otherwise return None."""

        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception as exc:
            logger.warning("Unable to read JSON file %s: %s", path, exc)
            return None

    def _extract_class_mapping(self, payload: dict | list) -> dict[int, str]:
        """Extract a class-index mapping from a JSON payload."""

        if isinstance(payload, list):
            return {index: str(label) for index, label in enumerate(payload)}

        if not isinstance(payload, dict):
            return {}

        if "class_mapping" in payload:
            return self._extract_class_mapping(payload["class_mapping"])
        if "classes" in payload:
            return self._extract_class_mapping(payload["classes"])
        if "classes_in_order" in payload:
            return self._extract_class_mapping(payload["classes_in_order"])
        if "index_to_label" in payload and isinstance(payload["index_to_label"], dict):
            return {
                int(index): str(label)
                for index, label in payload["index_to_label"].items()
                if str(index).isdigit()
            }
        if "label_to_index" in payload and isinstance(payload["label_to_index"], dict):
            return {
                int(index): str(label)
                for label, index in payload["label_to_index"].items()
                if str(index).isdigit()
            }
        if "model_summaries" in payload and isinstance(payload["model_summaries"], list):
            for model_summary in payload["model_summaries"]:
                splits = model_summary.get("splits") or {}
                for split_name in ("validation", "test"):
                    split_payload = splits.get(split_name) or {}
                    report_json = split_payload.get("classification_report_json") or {}
                    labels = [
                        key
                        for key in report_json.keys()
                        if key not in {"accuracy", "macro avg", "weighted avg"}
                    ]
                    if labels:
                        return {index: str(label) for index, label in enumerate(labels)}

        mapping: dict[int, str] = {}
        for key, value in payload.items():
            if str(key).isdigit() and isinstance(value, str):
                mapping[int(key)] = value
        return mapping

    def _extract_weights(self, payload: dict | list) -> tuple[dict[str, float], float | None]:
        """Extract optional per-model weights and a default macro-F1 weight."""

        if not isinstance(payload, dict):
            return {}, None

        raw_weights = payload.get("model_weights") or payload.get("weights") or {}
        if (
            not raw_weights
            and all(not str(key).isdigit() for key in payload.keys())
            and all(isinstance(value, (int, float)) for value in payload.values())
        ):
            raw_weights = payload

        weights: dict[str, float] = {}
        if isinstance(raw_weights, dict):
            for key, value in raw_weights.items():
                if isinstance(value, (int, float)):
                    key_text = str(key)
                    weights[key_text] = float(value)
                    weights[self._canonical_model_name(key_text)] = float(value)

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
                    weights[self._canonical_model_name(key_text)] = weight_value

        chosen_model_name = payload.get("chosen_model_name")
        prefix_test_macro_f1 = payload.get("test_macro_f1")
        if chosen_model_name and isinstance(prefix_test_macro_f1, (int, float)):
            key_text = str(chosen_model_name)
            weights[key_text] = float(prefix_test_macro_f1)
            weights[self._canonical_model_name(key_text)] = float(prefix_test_macro_f1)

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

    def _friendly_model_name(self, model_name: str) -> str:
        """Convert a model identifier into a short display name."""

        return MODEL_DISPLAY_NAMES.get(model_name, model_name.replace("_", " ").upper())

    def _canonical_model_name(self, model_name: str) -> str:
        """Normalize known model identifiers so exports stay stable."""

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

    def _build_model_identifier(self, base_name: str, feature_channels: list[str], model_path: Path) -> str:
        """Build a stable model identifier that distinguishes power-only variants."""

        if len(feature_channels) == len(POWER_ONLY_CHANNELS):
            return f"{base_name}_attacker4"

        if model_path.stem.lower() == "model" and len(feature_channels) == len(FEATURE_CHANNELS):
            return f"{base_name}_full7"

        return base_name
