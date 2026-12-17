import unittest
from unittest.mock import Mock, patch

import numpy as np

from yoro.dataset import WordAnnotation
from yoro.east_baseline import EastDetector, detect_text
from yoro.track_evaluation import score_tracks
from yoro.overlap import link_crops, polygon_iou
from yoro.types import TextBox, TextTrack, WordCrop


def box(frame, x=0):
    return TextBox(frame, ((x, 0), (x+10, 0), (x+10, 5), (x, 5)))


def crop(frame, x=0):
    return WordCrop(box(frame, x), b"image")


class VideoTrackTests(unittest.TestCase):
    def test_source_coordinates_and_corner_order_after_padding(self):
        detector = EastDetector.__new__(EastDetector)
        detector.size = (64, 64)
        detector.model = Mock()
        # A 128x64 frame is scaled by 1/2 and padded 16 pixels at the top.
        detector.model.detect.return_value = ([np.array([[4, 28], [4, 18], [24, 18], [24, 28]])], [0.9])
        (result,) = detector.detect(np.zeros((64, 128, 3), np.uint8), 7)
        self.assertEqual(result, TextBox(7, ((8, 4), (48, 4), (48, 24), (8, 24))))

    def test_encoded_frame_api(self):
        import cv2
        ok, encoded = cv2.imencode(".png", np.zeros((6, 8, 3), np.uint8))
        self.assertTrue(ok)
        with patch("yoro.east_baseline._load_detector") as load:
            load.return_value.detect.return_value = (box(3),)
            self.assertEqual(detect_text(encoded.tobytes(), 3), (box(3),))
            frame, index = load.return_value.detect.call_args.args
            self.assertEqual((frame.shape, index), ((6, 8, 3), 3))
        with self.assertRaises(ValueError):
            detect_text(b"", 3)

    def test_overlapping_tracks_remain_one_to_one(self):
        tracks = link_crops("v", [crop(2), crop(1), crop(2, 1)])
        self.assertEqual([len(t.crops) for t in tracks], [2, 1])
        self.assertEqual([c.box.frame_index for c in tracks[0].crops], [1, 2])
        self.assertEqual(link_crops("v", []), ())

    def test_iou_is_independent_of_annotation_corner_order(self):
        ordered = box(1)
        a, b, c, d = ordered.corners
        crossing = TextBox(1, (a, b, d, c))
        self.assertEqual(polygon_iou(crossing, ordered), 1.0)

    def test_missing_frame_limit_expires_track(self):
        tracks = link_crops("v", [crop(1), crop(4), crop(8)], max_gap=2)
        self.assertEqual([len(t.crops) for t in tracks], [2, 1])
        self.assertEqual(polygon_iou(box(1), box(1, 10)), 0)
        self.assertEqual(polygon_iou(box(1), box(1)), 1)

    def test_misses_and_extra_tracks_survive_evaluation(self):
        gt = [WordAnnotation(1, "a", box(1).corners, "Exit", "HIGH"),
              WordAnnotation(1, "b", box(1, 30).corners, "Open", "HIGH")]
        # A prediction on an unlabeled frame must not lower box precision.
        pred = [TextTrack("v", "p", (crop(1), crop(2))),
                TextTrack("v", "extra", (crop(1, 80),))]
        out = score_tracks(pred, gt, {1}, {"a": "Exit", "b": "Open"}, {"p": "EXIT", "extra": "x"})
        self.assertEqual(out["box_recall"], 0.5)
        self.assertEqual(out["box_precision"], 0.5)
        self.assertEqual(out["word_recall"], 0.5)
        self.assertEqual(out["unmatched_predicted_tracks_on_labeled_frames"], 1)

    def test_short_fragment_does_not_count_as_whole_track(self):
        gt = [WordAnnotation(i, "a", box(i).corners, "Exit", "HIGH") for i in (1, 2, 3)]
        out = score_tracks([TextTrack("v", "p", (crop(1),))], gt, {1, 2, 3}, {"a": "Exit"}, {"p": "Exit"})
        self.assertEqual(out["matched_boxes"], 1)
        self.assertEqual(out["matched_readable_tracks"], 0)
        self.assertEqual(out["word_recall"], 0)


if __name__ == "__main__":
    unittest.main()
