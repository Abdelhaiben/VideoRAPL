"""Post-collection analysis pipeline for power derivation and ML inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import (
    DEFAULT_INCLUDE_POWER_ONLY_MODELS,
    FEATURE_CHANNELS,
    MIN_ANALYSIS_WINDOWS,
    POWER_COLUMNS,
    RAW_COLUMNS,
    STRIDE_SAMPLES,
    WINDOW_SIZE_SAMPLES,
)
from ensemble import EnsemblePredictor
from postprocessing.smoothing import PredictionSmoother
from utils import compute_power_w, detect_counter_reset

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Structured output returned by the Analyzer."""

    success: bool
    error_message: str
    raw_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    windows_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    segments: list[dict] = field(default_factory=list)
    total_duration_s: float = 0.0
    sample_count: int = 0
    window_count: int = 0
    models_used: list[str] = field(default_factory=list)
    include_power_only_models: bool = False


class Analyzer:
    """Convert raw samples into power timelines, windows, and ensemble predictions."""

    def __init__(
        self,
        predictor: EnsemblePredictor | None = None,
        smoother: PredictionSmoother | None = None,
        include_power_only_models: bool | None = None,
    ) -> None:
        self.predictor = predictor or EnsemblePredictor(
            include_power_only_models=include_power_only_models
            if include_power_only_models is not None
            else DEFAULT_INCLUDE_POWER_ONLY_MODELS
        )
        self.smoother = smoother or PredictionSmoother()

    def analyze(self, raw_data: list) -> AnalysisResult:
        """Run the full post-session analysis pipeline on collected raw samples."""

        if not raw_data:
            return self._failure_result("Session too short. Please collect at least 15 seconds of data.")

        if not self.predictor.has_workload_models:
            return self._failure_result(
                "No trained models found. Please copy model files to the models/ directory."
            )

        raw_df = self._build_raw_dataframe(raw_data)
        if raw_df.empty:
            return self._failure_result("Session too short. Please collect at least 15 seconds of data.")

        raw_df = self._compute_power_columns(raw_df)
        total_duration_s = float(raw_df["elapsed_s"].iloc[-1]) if not raw_df.empty else 0.0
        sample_count = len(raw_df)

        feature_df = raw_df[["timestamp", "elapsed_s", *FEATURE_CHANNELS]].copy()
        feature_df = feature_df.dropna(subset=FEATURE_CHANNELS).reset_index(drop=True)

        if len(feature_df) < WINDOW_SIZE_SAMPLES:
            return self._failure_result(
                "Session too short. Please collect at least 15 seconds of data.",
                raw_df=raw_df,
                total_duration_s=total_duration_s,
                sample_count=sample_count,
            )

        windows_df, prediction_records = self._build_prediction_windows(feature_df)
        window_count = len(windows_df)
        if window_count < MIN_ANALYSIS_WINDOWS:
            return self._failure_result(
                "Not enough data to analyze. Please collect longer.",
                raw_df=raw_df,
                windows_df=windows_df,
                total_duration_s=total_duration_s,
                sample_count=sample_count,
                window_count=window_count,
            )

        smoothed_predictions = self.smoother.smooth(prediction_records)
        segments = self.smoother.build_segments(smoothed_predictions)

        for index, smoothed_prediction in enumerate(smoothed_predictions):
            windows_df.loc[index, "raw_label"] = smoothed_prediction.get(
                "raw_label",
                windows_df.loc[index, "raw_label"],
            )
            windows_df.loc[index, "raw_display_label"] = smoothed_prediction.get(
                "raw_display_label",
                windows_df.loc[index, "raw_display_label"],
            )
            windows_df.loc[index, "raw_confidence"] = smoothed_prediction.get(
                "raw_confidence",
                windows_df.loc[index, "raw_confidence"],
            )
            windows_df.loc[index, "label"] = smoothed_prediction["label"]
            windows_df.loc[index, "predicted_label"] = smoothed_prediction["label"]
            windows_df.loc[index, "smoothed_label"] = smoothed_prediction["label"]
            windows_df.loc[index, "display_label"] = smoothed_prediction.get(
                "display_label",
                windows_df.loc[index, "display_label"],
            )
            windows_df.loc[index, "smoothed_display_label"] = windows_df.loc[index, "display_label"]

        return AnalysisResult(
            success=True,
            error_message="",
            raw_df=raw_df,
            windows_df=windows_df,
            segments=segments,
            total_duration_s=total_duration_s,
            sample_count=sample_count,
            window_count=window_count,
            models_used=self.predictor.get_loaded_model_names(),
            include_power_only_models=self.predictor.include_power_only_models,
        )

    def _build_raw_dataframe(self, raw_data: list[dict]) -> pd.DataFrame:
        """Create the base raw dataframe and derive elapsed time."""

        raw_df = pd.DataFrame(raw_data)
        for column in RAW_COLUMNS:
            if column not in raw_df.columns:
                raw_df[column] = np.nan

        raw_df = raw_df[RAW_COLUMNS].copy()
        raw_df["timestamp"] = pd.to_numeric(raw_df["timestamp"], errors="coerce")
        raw_df = raw_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        for column in RAW_COLUMNS[1:]:
            raw_df[column] = pd.to_numeric(raw_df[column], errors="coerce")

        if raw_df.empty:
            return raw_df

        raw_df["elapsed_s"] = raw_df["timestamp"] - float(raw_df["timestamp"].iloc[0])
        return raw_df

    def _compute_power_columns(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Convert consecutive energy counter deltas into power estimates."""

        df = raw_df.copy()
        energy_to_power = {
            "pkg_uj": "power_pkg_W",
            "core_uj": "power_core_W",
            "uncore_uj": "power_uncore_W",
            "dram_uj": "power_dram_W",
        }

        for power_column in POWER_COLUMNS:
            df[power_column] = np.nan

        for index in range(1, len(df)):
            elapsed_s = float(df.at[index, "timestamp"] - df.at[index - 1, "timestamp"])
            if elapsed_s <= 0:
                continue

            for energy_column, power_column in energy_to_power.items():
                current_uj = df.at[index, energy_column]
                previous_uj = df.at[index - 1, energy_column]

                if pd.isna(current_uj) or pd.isna(previous_uj):
                    continue
                if detect_counter_reset(float(current_uj), float(previous_uj)):
                    continue

                df.at[index, power_column] = compute_power_w(
                    current_uj=float(current_uj),
                    previous_uj=float(previous_uj),
                    elapsed_s=elapsed_s,
                )

        df[POWER_COLUMNS] = df[POWER_COLUMNS].ffill().fillna(0.0)
        return df

    def _build_prediction_windows(self, feature_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
        """Create sliding windows, run inference, and prepare smoothing records."""

        records: list[dict] = []
        predictions: list[dict] = []

        for start_index in range(0, len(feature_df) - WINDOW_SIZE_SAMPLES + 1, STRIDE_SAMPLES):
            window_df = feature_df.iloc[start_index : start_index + WINDOW_SIZE_SAMPLES].copy()
            raw_window = window_df[FEATURE_CHANNELS].to_numpy(dtype=np.float32)
            predicted_label, confidence, all_probs = self.predictor.predict(raw_window)
            resolution = None
            if predicted_label == "youtube_video":
                resolution = self.predictor.predict_resolution(raw_window, workload_type="youtube")
            elif predicted_label == "vlc_playback":
                resolution = self.predictor.predict_resolution(raw_window, workload_type="vlc")

            display_label = self.predictor.get_display_label(predicted_label, resolution)

            center_row = window_df.iloc[len(window_df) // 2]
            prediction = {
                "timestamp": float(center_row["elapsed_s"]),
                "label": predicted_label,
                "confidence": float(confidence),
                "display_label": display_label,
                "window_start_s": float(window_df["elapsed_s"].iloc[0]),
                "window_end_s": float(window_df["elapsed_s"].iloc[-1]),
                "all_probs": all_probs,
            }
            predictions.append(prediction)

            records.append(
                {
                    "elapsed_s": float(center_row["elapsed_s"]),
                    "timestamp": float(center_row["timestamp"]),
                    "label": predicted_label,
                    "predicted_label": predicted_label,
                    "display_label": display_label,
                    "raw_label": predicted_label,
                    "raw_display_label": display_label,
                    "raw_confidence": float(confidence),
                    "smoothed_label": predicted_label,
                    "smoothed_display_label": display_label,
                    "confidence": float(confidence),
                    "power_pkg_W": float(center_row["power_pkg_W"]),
                    "power_core_W": float(center_row["power_core_W"]),
                    "power_uncore_W": float(center_row["power_uncore_W"]),
                    "power_dram_W": float(center_row["power_dram_W"]),
                }
            )

        windows_df = pd.DataFrame.from_records(records)
        if not windows_df.empty:
            windows_df["confidence"] = pd.to_numeric(windows_df["confidence"], errors="coerce").fillna(0.0)
        logger.info("Built %d analysis window(s).", len(windows_df))
        return windows_df, predictions

    def _failure_result(
        self,
        error_message: str,
        raw_df: pd.DataFrame | None = None,
        windows_df: pd.DataFrame | None = None,
        total_duration_s: float = 0.0,
        sample_count: int = 0,
        window_count: int = 0,
    ) -> AnalysisResult:
        """Construct a consistent failure result payload."""

        logger.warning("Analysis failed: %s", error_message)
        return AnalysisResult(
            success=False,
            error_message=error_message,
            raw_df=raw_df if raw_df is not None else pd.DataFrame(),
            windows_df=windows_df if windows_df is not None else pd.DataFrame(),
            segments=[],
            total_duration_s=total_duration_s,
            sample_count=sample_count,
            window_count=window_count,
            models_used=self.predictor.get_loaded_model_names(),
            include_power_only_models=self.predictor.include_power_only_models,
        )
