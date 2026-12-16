from .types import Recognizer, TextTrack, TrackPrediction, WordCrop
from .baselines import normalize_text
from collections.abc import Callable


def recognize_once(track: TextTrack, recognize: Recognizer, *, score: Callable[[WordCrop], float],) -> TrackPrediction:
    if not track.crops:
        return TrackPrediction(text=None, ocr_calls=0)

    best_crop = max(track.crops, key=score)
    result = recognize(best_crop)
    text = normalize_text(result.text)
    return TrackPrediction(text=text or None, ocr_calls=1)