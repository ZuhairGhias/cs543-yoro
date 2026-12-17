"""YORO's recognize-once policy: score every crop, run OCR on the best one."""

from collections.abc import Callable

from .baselines import normalize_text
from .types import Recognizer, TextTrack, TrackPrediction, WordCrop


def recognize_once(
    track: TextTrack,
    recognize: Recognizer,
    *,
    score: Callable[[WordCrop], float],
) -> TrackPrediction:
    if not track.crops:
        return TrackPrediction(text=None, ocr_calls=0)

    # max() keeps the earliest crop on ties.
    best_crop = max(track.crops, key=score)
    text = normalize_text(recognize(best_crop).text)
    return TrackPrediction(text=text or None, ocr_calls=1, selected=best_crop)
