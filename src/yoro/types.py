from collections.abc import Callable
from dataclasses import dataclass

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
    confidence: float | None = None


@dataclass(frozen=True)
class TrackPrediction:
    text: str | None
    ocr_calls: int


Recognizer = Callable[[WordCrop], OCRResult]
Policy = Callable[[TextTrack, Recognizer], TrackPrediction]
