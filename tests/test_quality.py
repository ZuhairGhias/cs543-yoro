import unittest

from yoro.__main__ import fixture_ocr, fixture_track
from yoro.quality import recognize_once
from yoro.types import TrackPrediction

class RecognizeOnceTests(unittest.TestCase):
    def test_calls_ocr_only_highest_scoring_crop(self):
        track = fixture_track("demo", (b"EX1T", b" EXIT ", b"EXT"))
        scores = (0.2, 0.9, 0.5)
        recognized_frames = []

        def recognize(crop):
            recognized_frames.append(crop.box.frame_index)
            return fixture_ocr(crop)
        
        prediction = recognize_once(
            track, recognize, score=lambda crop: scores[crop.box.frame_index]
        )

        self.assertEqual(recognized_frames, [1])
        self.assertEqual(prediction, TrackPrediction(text="exit", ocr_calls=1))