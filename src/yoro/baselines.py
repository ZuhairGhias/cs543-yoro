from collections import Counter

from .types import Recognizer, TextTrack, TrackPrediction


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def first_crop(track: TextTrack, recognize: Recognizer) -> TrackPrediction:
    if not track.crops:
        return TrackPrediction(text=None, ocr_calls=0)

    text = normalize_text(recognize(track.crops[0]).text)
    return TrackPrediction(text=text or None, ocr_calls=1)


def majority_vote(track: TextTrack, recognize: Recognizer) -> TrackPrediction:
    votes: Counter[str] = Counter()
    for crop in track.crops:
        text = normalize_text(recognize(crop).text)
        if text:
            votes[text] += 1

    # Counter keeps tied entries in the order first encountered.
    winner = votes.most_common(1)
    text = winner[0][0] if winner else None
    return TrackPrediction(text=text, ocr_calls=len(track.crops))
