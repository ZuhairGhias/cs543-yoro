"""Local geometry-only baseline: greedy one-to-one polygon-IoU association."""

from collections import defaultdict
from collections.abc import Sequence

import cv2
import numpy as np

from .types import TextBox, TextTrack, WordCrop


def polygon_iou(first: TextBox, second: TextBox) -> float:
    a = np.asarray(first.corners, dtype=np.float32)
    b = np.asarray(second.corners, dtype=np.float32)
    if (a.max(axis=0) <= b.min(axis=0)).any() or (b.max(axis=0) <= a.min(axis=0)).any():
        return 0.0
    # Some ICDAR boxes list their corners in crossing order. Convex intersection
    # requires vertices in perimeter order, independent of the source winding.
    a, b = cv2.convexHull(a), cv2.convexHull(b)
    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    if min(area_a, area_b) <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    intersection = max(0.0, min(intersection, area_a, area_b))
    return intersection / (area_a + area_b - intersection)


def greedy_pairs(candidates):
    """Yield the strongest available (left, right) pairs; resolve ties by input order."""
    used_left, used_right = set(), set()
    for _, left, right in sorted(candidates, key=lambda entry: -entry[0]):
        if left not in used_left and right not in used_right:
            used_left.add(left)
            used_right.add(right)
            yield left, right


def link_crops(video_id: str, crops: Sequence[WordCrop], *, min_iou: float = 0.3,
               max_gap: int = 2) -> tuple[TextTrack, ...]:
    """Link overlapping boxes. max_gap counts missing frames between observations."""
    if not 0 < min_iou <= 1 or max_gap < 0:
        raise ValueError("min_iou must be in (0, 1] and max_gap must be nonnegative")
    frames = defaultdict(list)
    for crop in crops:
        frames[crop.box.frame_index].append(crop)

    tracks: list[list[WordCrop]] = []
    active = []
    for frame_index, observations in sorted(frames.items()):
        active = [i for i in active if frame_index - tracks[i][-1].box.frame_index <= max_gap + 1]
        candidates = []
        for i in active:
            for j, crop in enumerate(observations):
                overlap = polygon_iou(tracks[i][-1].box, crop.box)
                if overlap >= min_iou:
                    candidates.append((overlap, i, j))
        matched = set()
        for i, j in greedy_pairs(candidates):
            tracks[i].append(observations[j])
            matched.add(j)
        for j, crop in enumerate(observations):
            if j not in matched:
                active.append(len(tracks))
                tracks.append([crop])
    return tuple(TextTrack(video_id, f"pred-{i:05d}", tuple(track))
                 for i, track in enumerate(tracks, start=1))
