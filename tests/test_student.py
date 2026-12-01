import unittest

from yoro.__main__ import fixture_track
from yoro.student import labeled_crops


class StudentDataTests(unittest.TestCase):
    def test_sparse_label_matches_the_right_track_and_frame(self):
        first = fixture_track("sign-a", (b"a0", b"a1"))
        second = fixture_track("sign-b", (b"b0", b"b1"))
        labels = [{
            "video_id": second.video_id,
            "track_id": second.track_id,
            "frame_index": 1,
            "teacher_score": 0.85,
        }]

        examples = list(labeled_crops([first, second], labels))

        self.assertEqual(examples, [(second.crops[1], 0.85)])