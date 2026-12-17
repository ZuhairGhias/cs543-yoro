"""YORO's sequence-level end-to-end protocol (section 5.1, eqs. 13-14).

Each predicted stream contributes one reading, taken from the crop its
policy selected. A predicted stream recalls a ground-truth stream when

1. its reading matches the stream's transcription (``normalize_text``),
2. the selected crop's frame lies between the stream's first and last
   annotated frame, and
3. the selected box overlaps the stream's box in that frame with IoU > 0.5.

Every ground-truth stream can be recalled once, which penalizes fragmented
tracks. ``REC_s = N_r / N_g``, ``PRE_s = N_r / N_d`` and F is their harmonic
mean.

Choices the paper does not spell out (report them with the numbers):

* Ground-truth streams whose transcriptions are all don't-care are not
  counted in ``N_g``. A predicted stream whose selected box falls mostly
  inside a don't-care box (and recalls nothing) is not counted in ``N_d``,
  following the ICDAR convention.
* A predicted stream with an empty reading is not counted in ``N_d``.
* The stream transcription is its most common readable transcription.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .baselines import normalize_text
import cv2
import numpy as np

from .dataset import DONT_CARE, WordAnnotation, _reference_text
from .overlap import polygon_iou
from .types import Quadrilateral, TextBox, TextTrack, TrackPrediction

IOU_THRESHOLD = 0.5
DONT_CARE_COVERAGE = 0.5


def quad_iou(a: Quadrilateral, b: Quadrilateral) -> float:
    return polygon_iou(TextBox(0, a), TextBox(0, b))


def quad_coverage(inner: Quadrilateral, outer: Quadrilateral) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    a = cv2.convexHull(np.asarray(inner, dtype=np.float32))
    b = cv2.convexHull(np.asarray(outer, dtype=np.float32))
    area = cv2.contourArea(a)
    if area <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    return float(min(intersection, area) / area)


@dataclass
class SpottingCounts:
    recalled: int = 0  # N_r
    ground_truth: int = 0  # N_g
    detected: int = 0  # N_d

    def __iadd__(self, other: "SpottingCounts") -> "SpottingCounts":
        self.recalled += other.recalled
        self.ground_truth += other.ground_truth
        self.detected += other.detected
        return self

    @property
    def recall(self) -> float:
        return self.recalled / self.ground_truth if self.ground_truth else 0.0

    @property
    def precision(self) -> float:
        return self.recalled / self.detected if self.detected else 0.0

    @property
    def f_score(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass(frozen=True)
class _GTStream:
    text: str | None  # None = don't-care stream
    boxes: Mapping[int, Quadrilateral]
    dont_care_frames: frozenset[int]

    @property
    def start(self) -> int:
        return min(self.boxes)

    @property
    def end(self) -> int:
        return max(self.boxes)


def _gt_streams(annotations: Sequence[WordAnnotation]) -> dict[str, _GTStream]:
    by_track: dict[str, list[WordAnnotation]] = defaultdict(list)
    for ann in annotations:
        by_track[ann.track_id].append(ann)
    streams = {}
    for track_id, anns in by_track.items():
        reference = _reference_text(a.transcription for a in anns)
        streams[track_id] = _GTStream(
            text=normalize_text(reference) if reference is not None else None,
            boxes={a.frame_index: a.corners for a in anns},
            dont_care_frames=frozenset(
                a.frame_index for a in anns if a.transcription in DONT_CARE
            ),
        )
    return streams


def score_video(
    tracks: Sequence[TextTrack],
    predictions: Mapping[str, TrackPrediction],
    annotations: Sequence[WordAnnotation],
) -> SpottingCounts:
    """Score one video. ``predictions`` maps predicted track IDs to policy output."""
    streams = _gt_streams(annotations)
    counts = SpottingCounts(ground_truth=sum(s.text is not None for s in streams.values()))
    matched: set[str] = set()

    for track in tracks:
        prediction = predictions.get(track.track_id)
        if prediction is None or not prediction.text or prediction.selected is None:
            continue
        frame = prediction.selected.box.frame_index
        box = prediction.selected.box.corners
        text = normalize_text(prediction.text)

        best_id, best_iou, in_dont_care = None, IOU_THRESHOLD, False
        for gt_id, stream in streams.items():
            gt_box = stream.boxes.get(frame)
            if gt_box is None or not (stream.start <= frame <= stream.end):
                continue
            if stream.text is None or frame in stream.dont_care_frames:
                if quad_coverage(box, gt_box) > DONT_CARE_COVERAGE:
                    in_dont_care = True
                continue
            if gt_id in matched or stream.text != text:
                continue
            iou = quad_iou(box, gt_box)
            if iou > best_iou:
                best_id, best_iou = gt_id, iou

        if best_id is not None:
            matched.add(best_id)
            counts.recalled += 1
            counts.detected += 1
        elif not in_dont_care:
            counts.detected += 1
    return counts
