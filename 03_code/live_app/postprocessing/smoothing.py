"""Prediction smoothing for stable workload timelines.

The ML ensemble predicts one label per analysis window. Window-by-window output
can flicker when workloads have similar power signatures, so this module turns
raw model predictions into a stable timeline with four lightweight passes:

1. confidence thresholding,
2. rolling majority voting,
3. switch hysteresis,
4. short-segment merging.

The logic is intentionally independent from PyQt so it can be tested without
starting the desktop application.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from config import (
    CONFIDENCE_THRESHOLD,
    LABEL_COLORS,
    MERGE_SHORT_SEGMENTS,
    MIN_SEGMENT_DURATION_SECONDS,
    SAMPLING_INTERVAL_S,
    SWITCH_CONFIRMATION_WINDOWS,
    VOTING_MIN_AGREE,
    VOTING_WINDOW_SIZE,
    WINDOW_SIZE_SAMPLES,
)

StateKey = tuple[str, str]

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


class PredictionSmoother:
    """Stabilize per-window workload predictions before building segments."""

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        voting_window_size: int = VOTING_WINDOW_SIZE,
        voting_min_agree: int = VOTING_MIN_AGREE,
        switch_confirmation_windows: int = SWITCH_CONFIRMATION_WINDOWS,
        min_segment_duration_seconds: float = MIN_SEGMENT_DURATION_SECONDS,
        merge_short_segments: bool = MERGE_SHORT_SEGMENTS,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.voting_window_size = max(int(voting_window_size), 1)
        self.voting_min_agree = min(max(int(voting_min_agree), 1), self.voting_window_size)
        self.switch_confirmation_windows = max(int(switch_confirmation_windows), 1)
        self.min_segment_duration_seconds = max(float(min_segment_duration_seconds), 0.0)
        self.merge_short_segments = bool(merge_short_segments)

    def smooth(self, predictions: list[dict]) -> list[dict]:
        """Return stabilized predictions while preserving raw prediction fields."""

        if not predictions:
            return []

        prepared = self._prepare_predictions(predictions)
        thresholded = self._apply_confidence_threshold(prepared)
        voted = self._apply_majority_vote(thresholded)
        stable = self._apply_switch_hysteresis(voted)

        if self.merge_short_segments:
            stable = self._merge_short_segments(stable)

        return stable

    def build_segments(self, smoothed: list[dict]) -> list[dict]:
        """Build display-ready timeline segments from smoothed predictions."""

        segments = self._prediction_segments(smoothed)
        return [
            {
                "label": segment["label"],
                "display_label": segment["display_label"],
                "start_time": segment["start_time"],
                "end_time": segment["end_time"],
                "duration_s": segment["duration_s"],
                "avg_confidence": segment["avg_confidence"],
                "color": LABEL_COLORS.get(segment["label"], LABEL_COLORS["uncertain"]),
            }
            for segment in segments
        ]

    def _prepare_predictions(self, predictions: list[dict]) -> list[dict]:
        """Copy records and preserve raw model output before smoothing edits."""

        prepared: list[dict] = []
        for prediction in predictions:
            current = dict(prediction)
            raw_label = str(current.get("raw_label", current.get("label", "uncertain")))
            raw_display_label = str(
                current.get(
                    "raw_display_label",
                    current.get("display_label", self._default_display_label(raw_label)),
                )
            )
            raw_confidence = float(current.get("raw_confidence", current.get("confidence", 0.0)))

            current["raw_label"] = raw_label
            current["raw_display_label"] = raw_display_label
            current["raw_confidence"] = raw_confidence
            current["label"] = str(current.get("label", raw_label))
            current["display_label"] = str(
                current.get("display_label", self._default_display_label(current["label"]))
            )
            current["confidence"] = float(current.get("confidence", raw_confidence))
            prepared.append(current)

        return prepared

    def _apply_confidence_threshold(self, predictions: list[dict]) -> list[dict]:
        """Convert low-confidence windows to the explicit uncertain class."""

        thresholded: list[dict] = []
        for prediction in predictions:
            current = dict(prediction)
            if float(current.get("confidence", 0.0)) < self.confidence_threshold:
                self._apply_state(current, ("uncertain", DISPLAY_NAMES["uncertain"]))
            thresholded.append(current)
        return thresholded

    def _apply_majority_vote(self, predictions: list[dict]) -> list[dict]:
        """Smooth short-lived noise using the most common recent state.

        The state includes both the internal class and the display label. That
        means resolution labels such as "YouTube 1440p" are stabilized too.
        A new majority is only trusted after enough recent windows agree. This
        restores the steadier behavior from the earlier app version.
        """

        voted: list[dict] = []
        previous_key: StateKey | None = None

        for index, prediction in enumerate(predictions):
            current = dict(prediction)
            window = predictions[max(0, index - self.voting_window_size + 1) : index + 1]
            counts = Counter(self._state_key(item) for item in window)
            top_count = max(counts.values())
            top_keys = {key for key, count in counts.items() if count == top_count}

            if top_count < self.voting_min_agree and previous_key is not None:
                candidate_key = previous_key
            elif previous_key in top_keys:
                candidate_key = previous_key
            else:
                candidate_key = next(
                    self._state_key(item)
                    for item in reversed(window)
                    if self._state_key(item) in top_keys
                )

            self._apply_state(current, candidate_key)
            current["voted_label"] = candidate_key[0]
            current["voted_display_label"] = candidate_key[1]
            voted.append(current)
            previous_key = candidate_key

        return voted

    def _apply_switch_hysteresis(self, predictions: list[dict]) -> list[dict]:
        """Require repeated evidence before switching to a different state."""

        if not predictions:
            return []

        stable: list[dict] = []
        accepted_key = self._state_key(predictions[0])
        pending_key: StateKey | None = None
        pending_count = 0

        for index, prediction in enumerate(predictions):
            current = dict(prediction)
            voted_key = self._state_key(prediction)

            if index == 0 or voted_key == accepted_key:
                pending_key = None
                pending_count = 0
            else:
                if voted_key == pending_key:
                    pending_count += 1
                else:
                    pending_key = voted_key
                    pending_count = 1

                if pending_count >= self.switch_confirmation_windows:
                    accepted_key = pending_key
                    pending_key = None
                    pending_count = 0

            self._apply_state(current, accepted_key)
            stable.append(current)

        return stable

    def _merge_short_segments(self, predictions: list[dict]) -> list[dict]:
        """Merge tiny final segments into the best neighboring segment."""

        merged = [dict(prediction) for prediction in predictions]
        if self.min_segment_duration_seconds <= 0:
            return merged

        while True:
            segments = self._prediction_segments(merged)
            if len(segments) <= 1:
                break

            total_duration_s = max(segments[-1]["end_time"] - segments[0]["start_time"], 0.0)
            if total_duration_s < self.min_segment_duration_seconds * 2:
                break

            short_segment = next(
                (
                    segment
                    for segment in segments
                    if segment["duration_s"] < self.min_segment_duration_seconds
                ),
                None,
            )
            if short_segment is None:
                break

            previous_segment = self._segment_by_index(segments, short_segment["segment_index"] - 1)
            next_segment = self._segment_by_index(segments, short_segment["segment_index"] + 1)
            merge_target = self._choose_merge_target(previous_segment, next_segment)
            if merge_target is None:
                break

            target_key = (merge_target["label"], merge_target["display_label"])
            for prediction_index in range(short_segment["start_idx"], short_segment["end_idx"] + 1):
                self._apply_state(merged[prediction_index], target_key)

        return merged

    def _prediction_segments(self, predictions: list[dict]) -> list[dict[str, Any]]:
        """Build intermediate segments with source prediction index ranges."""

        if not predictions:
            return []

        segments: list[dict[str, Any]] = []
        start_idx = 0

        for index in range(1, len(predictions) + 1):
            is_boundary = index == len(predictions) or self._state_key(predictions[index]) != self._state_key(
                predictions[index - 1]
            )
            if not is_boundary:
                continue

            chunk = predictions[start_idx:index]
            first = chunk[0]
            last = chunk[-1]
            start_time = self._window_start_time(first)
            end_time = self._window_end_time(last)
            duration_s = max(end_time - start_time, 0.0)
            avg_confidence = sum(float(item.get("confidence", 0.0)) for item in chunk) / len(chunk)

            segments.append(
                {
                    "segment_index": len(segments),
                    "start_idx": start_idx,
                    "end_idx": index - 1,
                    "label": last["label"],
                    "display_label": last.get("display_label", self._default_display_label(last["label"])),
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration_s": duration_s,
                    "avg_confidence": avg_confidence,
                }
            )
            start_idx = index

        return segments

    def _choose_merge_target(self, previous_segment: dict | None, next_segment: dict | None) -> dict | None:
        """Choose the neighbor that should absorb a short segment."""

        if previous_segment is None and next_segment is None:
            return None
        if previous_segment is None:
            return next_segment
        if next_segment is None:
            return previous_segment

        if self._segment_state(previous_segment) == self._segment_state(next_segment):
            return previous_segment
        if next_segment["avg_confidence"] > previous_segment["avg_confidence"]:
            return next_segment
        if previous_segment["avg_confidence"] > next_segment["avg_confidence"]:
            return previous_segment
        if next_segment["duration_s"] > previous_segment["duration_s"]:
            return next_segment
        return previous_segment

    def _segment_by_index(self, segments: list[dict], segment_index: int) -> dict | None:
        """Return one intermediate segment by its sequence index."""

        return next((segment for segment in segments if segment["segment_index"] == segment_index), None)

    def _segment_state(self, segment: dict) -> StateKey:
        """Return the label/display pair used to compare segments."""

        return (
            str(segment.get("label", "uncertain")),
            str(segment.get("display_label", self._default_display_label(str(segment.get("label", "uncertain"))))),
        )

    def _state_key(self, prediction: dict) -> StateKey:
        """Return the label/display pair used by voting and hysteresis."""

        label = str(prediction.get("label", "uncertain"))
        display_label = str(prediction.get("display_label", self._default_display_label(label)))
        return label, display_label

    def _apply_state(self, prediction: dict, state_key: StateKey) -> None:
        """Apply a final or intermediate label/display state to a prediction."""

        prediction["label"] = state_key[0]
        prediction["display_label"] = state_key[1]

    def _default_display_label(self, label: str) -> str:
        """Return the default UI label for an internal workload class."""

        return DISPLAY_NAMES.get(label, label.replace("_", " ").title())

    def _window_start_time(self, prediction: dict) -> float:
        """Return the window start time in elapsed session seconds."""

        fallback = float(prediction.get("timestamp", 0.0)) - self._window_span_s() / 2.0
        return max(float(prediction.get("window_start_s", fallback)), 0.0)

    def _window_end_time(self, prediction: dict) -> float:
        """Return the window end time in elapsed session seconds."""

        fallback = float(prediction.get("timestamp", 0.0)) + self._window_span_s() / 2.0
        return max(float(prediction.get("window_end_s", fallback)), 0.0)

    def _window_span_s(self) -> float:
        """Return the duration covered by one model input window."""

        return WINDOW_SIZE_SAMPLES * SAMPLING_INTERVAL_S
