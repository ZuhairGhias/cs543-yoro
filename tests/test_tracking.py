import unittest

import cv2
import numpy as np

from yoro.crops import crop_from_box
from yoro.tracking import link_crops
from yoro.types import TextBox

WORDS = {"a": "EXIT", "b": "OPEN", "c": "TAXI"}


def make_frame_crops(frame, rng):
    """Three words moving at different speeds; noise/blur varies per frame."""
    canvas = np.full((240, 480, 3), 200, np.uint8)
    out, gt = [], {}
    for k, (tid, word) in enumerate(WORDS.items()):
        x, y = 20 + 6 * frame * (k + 1), 20 + 70 * k
        cv2.putText(canvas, word, (x, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30 + 60 * k), 3)
        corners = ((x, y), (x + 130, y), (x + 130, y + 45), (x, y + 45))
        out.append(TextBox(frame, tuple((float(a), float(b)) for a, b in corners)))
        gt[(frame, corners[0])] = tid
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.5 + 0.3 * (frame % 3))
    canvas = np.clip(canvas + rng.normal(0, 4, canvas.shape), 0, 255).astype(np.uint8)
    return [crop_from_box(canvas, b) for b in out], gt


class AppearanceTrackerTests(unittest.TestCase):
    def test_links_annotated_boxes_into_three_clean_tracks(self):
        rng = np.random.default_rng(0)
        crops, gt = [], {}
        for f in range(10):
            c, g = make_frame_crops(f, rng)
            crops += c
            gt.update(g)
        tracks = link_crops("v", crops)
        assert len(tracks) == 3
        for t in tracks:
            ids = {gt[(c.box.frame_index, c.box.corners[0])] for c in t.crops}
            assert len(ids) == 1 and len(t.crops) == 10


    def test_gap_and_empty(self):
        assert link_crops("v", []) == ()
        rng = np.random.default_rng(1)
        crops = []
        for f in (0, 1, 3, 4):  # frame 2 missed
            crops += make_frame_crops(f, rng)[0]
        assert len(link_crops("v", crops)) == 3
