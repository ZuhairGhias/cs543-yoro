"""Appearance + Hungarian association of word crops into tracks (YORO 3.3.2)."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .crops import decode_image
from .types import TextTrack, WordCrop

Embedder = Callable[[WordCrop], np.ndarray]


def handcrafted_embedding(crop: WordCrop) -> np.ndarray:
    """Training-free grayscale/HSV embedding for annotated or EAST crops."""
    small = cv2.resize(decode_image(crop.image), (64, 16), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    gray -= gray.mean()
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
    parts = [part / (np.linalg.norm(part) + 1e-7) for part in (gray, hist)]
    embedding = np.concatenate(parts)
    return embedding / (np.linalg.norm(embedding) + 1e-7)


@dataclass(frozen=True)
class TrackerConfig:
    max_appearance_distance: float = 0.5
    max_center_shift: float = 1.0
    spatial_weight: float = 0.3
    max_gap: int = 2
    ema: float = 0.5


class _LiveTrack:
    def __init__(self, track_id: str, crop: WordCrop, embedding: np.ndarray):
        self.track_id = track_id
        self.crops = [crop]
        self.embedding = embedding

    @property
    def last_frame(self) -> int:
        return self.crops[-1].box.frame_index


def _geometry(crop: WordCrop) -> tuple[np.ndarray, float]:
    points = np.array(crop.box.corners, dtype=np.float32)
    center = points.mean(axis=0)
    diagonal = float(np.linalg.norm(points[0] - points[2]))
    return center, diagonal


def link_crops(
    video_id: str,
    crops: Sequence[WordCrop],
    embed: Embedder = handcrafted_embedding,
    config: TrackerConfig = TrackerConfig(),
) -> tuple[TextTrack, ...]:
    by_frame: dict[int, list[WordCrop]] = defaultdict(list)
    for crop in crops:
        by_frame[crop.box.frame_index].append(crop)

    live: list[_LiveTrack] = []
    done: list[_LiveTrack] = []
    next_id = 0

    for frame in sorted(by_frame):
        current = by_frame[frame]
        embeddings = [embed(crop) for crop in current]
        # max_gap counts frames skipped between sightings (0 = consecutive only)
        done.extend(t for t in live if frame - t.last_frame - 1 > config.max_gap)
        live = [t for t in live if frame - t.last_frame - 1 <= config.max_gap]

        matched: set[int] = set()
        if live:
            invalid = 1e6
            cost = np.full((len(live), len(current)), invalid)
            for i, track in enumerate(live):
                old_center, old_diagonal = _geometry(track.crops[-1])
                for j, crop in enumerate(current):
                    new_center, new_diagonal = _geometry(crop)
                    shift = float(np.linalg.norm(old_center - new_center)) / max(
                        old_diagonal, new_diagonal, 1.0
                    )
                    appearance = 1.0 - float(track.embedding @ embeddings[j])
                    if (
                        shift <= config.max_center_shift
                        and appearance <= config.max_appearance_distance
                    ):
                        cost[i, j] = appearance + config.spatial_weight * shift

            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < invalid:
                    track = live[i]
                    track.crops.append(current[j])
                    updated = (
                        config.ema * track.embedding
                        + (1.0 - config.ema) * embeddings[j]
                    )
                    track.embedding = updated / (np.linalg.norm(updated) + 1e-7)
                    matched.add(j)

        for j, crop in enumerate(current):
            if j not in matched:
                live.append(_LiveTrack(str(next_id), crop, embeddings[j]))
                next_id += 1

    tracks = sorted(
        done + live,
        key=lambda track: (track.crops[0].box.frame_index, int(track.track_id)),
    )
    return tuple(
        TextTrack(video_id, track.track_id, tuple(track.crops)) for track in tracks
    )