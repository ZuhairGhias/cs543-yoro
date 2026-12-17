"""Baselines that read the first crop or every crop of a track (YORO section 5.3)."""

from collections import Counter

from .types import Recognizer, TextTrack, TrackPrediction


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def first_crop(track: TextTrack, recognize: Recognizer) -> TrackPrediction:
    if not track.crops:
        return TrackPrediction(text=None, ocr_calls=0)

    crop = track.crops[0]
    text = normalize_text(recognize(crop).text)
    return TrackPrediction(text=text or None, ocr_calls=1, selected=crop)


def majority_vote(track: TextTrack, recognize: Recognizer) -> TrackPrediction:
    """Most frequent nonblank reading (the paper's HFP baseline).

    Ties go to the reading seen first. The selected crop is the earliest crop
    that produced the winning reading.
    """
    votes: Counter[str] = Counter()
    first_seen = {}
    for crop in track.crops:
        text = normalize_text(recognize(crop).text)
        if text:
            votes[text] += 1
            first_seen.setdefault(text, crop)

    # Counter keeps tied entries in the order first encountered.
    winner = votes.most_common(1)
    text = winner[0][0] if winner else None
    return TrackPrediction(text=text, ocr_calls=len(track.crops), selected=first_seen.get(text))


def max_confidence(track: TextTrack, recognize: Recognizer) -> TrackPrediction:
    """Reading with the highest recognizer confidence (the paper's PCW baseline).

    The paper scores a reading by its mean character probability, so that is
    what this uses (``OCRResult.char_mean``); it falls back to the sequence
    confidence when the recognizer does not report per-character values.
    """
    best = None
    for crop in track.crops:
        result = recognize(crop)
        text = normalize_text(result.text)
        if not text:
            continue
        score = result.char_mean if result.char_mean is not None else result.confidence
        score = 0.0 if score is None else score
        if best is None or score > best[0]:
            best = (score, text, crop)
    if best is None:
        return TrackPrediction(text=None, ocr_calls=len(track.crops))
    return TrackPrediction(text=best[1], ocr_calls=len(track.crops), selected=best[2])
