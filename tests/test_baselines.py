import unittest

from yoro.__main__ import fixture_track
from yoro.baselines import first_crop, majority_vote, max_confidence
from yoro.evaluation import evaluate, low_quality_tracks, paper_test_tracks
from yoro.quality import recognize_once
from yoro.types import OCRResult


def ocr(confidences):
    def recognize(crop):
        value = confidences[crop.box.frame_index]
        return OCRResult(crop.image.decode(), confidence=value, char_mean=value)
    return recognize


class BaselineTests(unittest.TestCase):
    def test_selected_crop_is_reported(self):
        track = fixture_track("1", (b"EX1T", b"EXIT", b"EXIT", b"EXlT"))
        recognize = ocr((0.5, 0.4, 0.3, 0.9))
        self.assertIs(first_crop(track, recognize).selected, track.crops[0])
        vote = majority_vote(track, recognize)
        self.assertEqual(vote.text, "exit")
        self.assertIs(vote.selected, track.crops[1])
        pcw = max_confidence(track, recognize)
        self.assertEqual((pcw.text, pcw.ocr_calls), ("exlt", 4))
        self.assertIs(pcw.selected, track.crops[3])
        once = recognize_once(track, recognize, score=lambda c: -c.box.frame_index)
        self.assertIs(once.selected, track.crops[0])
        self.assertEqual(once.ocr_calls, 1)

    def test_qshr_and_paper_subsets(self):
        a = fixture_track("a", (b"EXIT", b"EXIT"))
        b = fixture_track("b", (b"OPEN", b"OPEN", b"OPEN"))
        q = {("fixture", "a", 0): "LOW", ("fixture", "a", 1): "HIGH",
             ("fixture", "b", 0): "HIGH", ("fixture", "b", 1): "HIGH",
             ("fixture", "b", 2): "HIGH"}
        refs = {("fixture", "a"): "EXIT", ("fixture", "b"): "OPEN"}
        m = evaluate((a, b), refs, ocr((1, 1, 1)), first_crop, q)
        self.assertEqual((m.word_accuracy, m.qshr), (1.0, 0.5))
        self.assertEqual(paper_test_tracks((a, b), q), (a,))
        self.assertEqual(low_quality_tracks((a, b), q, max_high=0.5), (a,))


if __name__ == "__main__":
    unittest.main()
