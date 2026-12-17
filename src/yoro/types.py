from collections.abc import Callable
from dataclasses import dataclass, field

Point = tuple[float, float]
Quadrilateral = tuple[Point, Point, Point, Point]
TrackKey = tuple[str, str]


@dataclass(frozen=True)
class TextBox:
    frame_index: int
    corners: Quadrilateral


@dataclass(frozen=True)
class WordCrop:
    box: TextBox
    image: bytes


@dataclass(frozen=True)
class TextTrack:
    """Crops in frame order, with a track ID scoped to one video."""

    video_id: str
    track_id: str
    crops: tuple[WordCrop, ...]


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float | None = None  # product of token probabilities
    char_mean: float | None = None  # mean character probability (PCW)


@dataclass(frozen=True)
class TrackPrediction:
    text: str | None
    ocr_calls: int
    # The crop whose reading became ``text`` (used for QSHR). Excluded from
    # equality so predictions compare by text and cost.
    selected: "WordCrop | None" = field(default=None, compare=False)


Recognizer = Callable[[WordCrop], OCRResult]
Policy = Callable[[TextTrack, Recognizer], TrackPrediction]
