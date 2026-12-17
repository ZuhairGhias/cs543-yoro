"""Track-level evaluation on annotated tracks (minimum-goal experiment).

``word_accuracy`` is the paper's RCR when every track is evaluated: the
fraction of tracks whose selected reading matches the reference after
``normalize_text`` (case and whitespace folded). ``qshr`` is the paper's
quality selection hitting rate (YORO eq. 11): the fraction of tracks whose
selected crop is annotated ``HIGH`` quality. It needs the per-crop quality
labels from ``dataset.load_icdar_qualities`` and a policy that reports the
crop it selected.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .baselines import normalize_text
from .types import Policy, Recognizer, TextTrack, TrackKey, TrackPrediction

QualityKey = tuple[str, str, int]  # (video_id, track_id, frame_index)


@dataclass(frozen=True)
class Metrics:
    track_count: int
    word_accuracy: float
    ocr_calls_per_track: float
    qshr: float | None = None


def evaluate(
    tracks: Sequence[TextTrack],
    references: Mapping[TrackKey, str],
    recognize: Recognizer,
    policy: Policy,
    qualities: Mapping[QualityKey, str] | None = None,
) -> Metrics:
    metrics, _ = evaluate_with_predictions(tracks, references, recognize, policy, qualities)
    return metrics


def evaluate_with_predictions(
    tracks: Sequence[TextTrack],
    references: Mapping[TrackKey, str],
    recognize: Recognizer,
    policy: Policy,
    qualities: Mapping[QualityKey, str] | None = None,
) -> tuple[Metrics, dict[TrackKey, TrackPrediction]]:
    """Like ``evaluate`` but also return every prediction, for failure analysis."""
    if not tracks:
        raise ValueError("Evaluation requires at least one text track.")

    correct = 0
    ocr_calls = 0
    hits = 0
    predictions = {}
    for track in tracks:
        key = (track.video_id, track.track_id)
        reference = normalize_text(references[key])
        prediction = policy(track, recognize)
        predictions[key] = prediction
        if prediction.text is not None and normalize_text(prediction.text) == reference:
            correct += 1
        ocr_calls += prediction.ocr_calls
        if qualities is not None and prediction.selected is not None:
            frame = prediction.selected.box.frame_index
            hits += qualities.get((track.video_id, track.track_id, frame), "") == "HIGH"

    n = len(tracks)
    qshr = hits / n if qualities is not None else None
    return Metrics(n, correct / n, ocr_calls / n, qshr), predictions


def paper_test_tracks(
    tracks: Sequence[TextTrack], qualities: Mapping[QualityKey, str]
) -> tuple[TextTrack, ...]:
    """Tracks with at least two different quality labels (YORO section 5.3 test set)."""
    kept = []
    for track in tracks:
        labels = {
            qualities.get((track.video_id, track.track_id, c.box.frame_index), "")
            for c in track.crops
        }
        labels.discard("")
        if len(labels) >= 2:
            kept.append(track)
    return tuple(kept)


def low_quality_tracks(
    tracks: Sequence[TextTrack], qualities: Mapping[QualityKey, str], max_high: float = 0.4
) -> tuple[TextTrack, ...]:
    """YORO's "extreme testing" set: tracks with at most 40% HIGH-quality crops."""
    kept = []
    for track in tracks:
        labels = [
            qualities.get((track.video_id, track.track_id, c.box.frame_index), "")
            for c in track.crops
        ]
        if labels and sum(q == "HIGH" for q in labels) / len(labels) <= max_high:
            kept.append(track)
    return tuple(kept)
