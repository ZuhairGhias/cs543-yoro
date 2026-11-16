from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .baselines import normalize_text
from .types import Policy, Recognizer, TextTrack, TrackKey


@dataclass(frozen=True)
class Metrics:
    track_count: int
    word_accuracy: float
    ocr_calls_per_track: float


def evaluate(
    tracks: Sequence[TextTrack],
    references: Mapping[TrackKey, str],
    recognize: Recognizer,
    policy: Policy,
) -> Metrics:
    if not tracks:
        raise ValueError("Evaluation requires at least one text track.")

    correct = 0
    ocr_calls = 0
    for track in tracks:
        reference = normalize_text(references[track.video_id, track.track_id])
        prediction = policy(track, recognize)
        if prediction.text is not None and normalize_text(prediction.text) == reference:
            correct += 1
        ocr_calls += prediction.ocr_calls

    return Metrics(len(tracks), correct / len(tracks), ocr_calls / len(tracks))
