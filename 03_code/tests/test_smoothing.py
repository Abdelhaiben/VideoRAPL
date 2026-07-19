"""Small assertion-based tests for prediction smoothing.

Run from the packaged ``03_code`` directory with:
    python tests/test_smoothing.py
"""

from __future__ import annotations

import sys
from pathlib import Path
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / 'live_app'))

from live_app.postprocessing.smoothing import PredictionSmoother


DISPLAY_LABELS = {
    "youtube_video": "YouTube",
    "vlc_playback": "VLC",
    "twitch_stream": "Twitch Stream",
    "idle": "Idle",
    "uncertain": "Uncertain",
}


def _prediction(label: str, confidence: float, start_s: float, end_s: float) -> dict:
    """Build one minimal prediction record for smoothing tests."""

    return {
        "timestamp": (start_s + end_s) / 2.0,
        "window_start_s": start_s,
        "window_end_s": end_s,
        "label": label,
        "display_label": DISPLAY_LABELS.get(label, label.replace("_", " ").title()),
        "confidence": confidence,
    }


def _sequence(labels: list[str], confidence: float = 0.90, step_s: float = 5.0) -> list[dict]:
    """Build evenly spaced prediction records from label names."""

    return [
        _prediction(label=label, confidence=confidence, start_s=index * step_s, end_s=(index + 1) * step_s)
        for index, label in enumerate(labels)
    ]


def test_noisy_single_window_change_removed() -> None:
    """A one-window VLC blip inside a YouTube run should not create a segment."""

    smoother = PredictionSmoother()
    predictions = _sequence(
        [
            "youtube_video",
            "youtube_video",
            "youtube_video",
            "youtube_video",
            "vlc_playback",
            "youtube_video",
            "youtube_video",
            "youtube_video",
        ]
    )

    smoothed = smoother.smooth(predictions)
    assert {prediction["label"] for prediction in smoothed} == {"youtube_video"}


def test_low_confidence_becomes_uncertain() -> None:
    """Predictions below the confidence threshold should become uncertain."""

    smoother = PredictionSmoother(merge_short_segments=False)
    smoothed = smoother.smooth([_prediction("idle", 0.40, 0.0, 5.0)])

    assert smoothed[0]["label"] == "uncertain"
    assert smoothed[0]["display_label"] == "Uncertain"
    assert smoothed[0]["raw_label"] == "idle"


def test_short_segment_is_merged() -> None:
    """A very short middle segment should be absorbed by its neighbors."""

    smoother = PredictionSmoother(
        voting_window_size=1,
        switch_confirmation_windows=1,
        min_segment_duration_seconds=5.0,
        merge_short_segments=True,
    )
    predictions = [
        _prediction("youtube_video", 0.92, 0.0, 6.0),
        _prediction("youtube_video", 0.91, 6.0, 12.0),
        _prediction("vlc_playback", 0.88, 12.0, 14.0),
        _prediction("youtube_video", 0.93, 14.0, 20.0),
        _prediction("youtube_video", 0.94, 20.0, 26.0),
    ]

    smoothed = smoother.smooth(predictions)
    segments = smoother.build_segments(smoothed)

    assert len(segments) == 1
    assert segments[0]["label"] == "youtube_video"


def test_stable_label_change_detected() -> None:
    """A repeated new label should survive voting and hysteresis."""

    smoother = PredictionSmoother()
    predictions = _sequence(
        [
            "youtube_video",
            "youtube_video",
            "youtube_video",
            "youtube_video",
            "youtube_video",
            "vlc_playback",
            "vlc_playback",
            "vlc_playback",
            "vlc_playback",
            "vlc_playback",
            "vlc_playback",
        ]
    )

    smoothed = smoother.smooth(predictions)
    segments = smoother.build_segments(smoothed)

    assert smoothed[-1]["label"] == "vlc_playback"
    assert segments[-1]["label"] == "vlc_playback"


def run_tests() -> None:
    """Run all smoothing tests without requiring pytest."""

    test_noisy_single_window_change_removed()
    test_low_confidence_becomes_uncertain()
    test_short_segment_is_merged()
    test_stable_label_change_detected()


if __name__ == "__main__":
    run_tests()
    print("All smoothing tests passed.")
