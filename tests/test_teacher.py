import unittest

import numpy as np

from yoro.teacher import build_teacher_template
from yoro.teacher import build_teacher_targets

class TeacherTemplateTests(unittest.TestCase):
    def test_averages_only_correct_readings(self):
        readings = [
            ("AB", np.array([[1.0, 0.0], [0.0, 1.0]])),
            ("ab", np.array([[3.0, 0.0], [0.0, 3.0]])),
            ("A", np.array([[100.0, 100.0]])),
        ]

        template = build_teacher_template("AB", readings)

        np.testing.assert_allclose(template, [[2.0, 0.0], [0.0, 2.0]])

    def test_returns_none_when_no_reading_matches(self):
        readings = [("A", np.array([[1.0, 0.0]]))]

        self.assertIsNone(build_teacher_template("AB", readings))

    def test_scores_shorter_reading_and_skips_empty_features(self):
        readings = [
            ("AB", np.array([[3.0, 0.0], [0.0, 4.0]])),
            ("A", np.array([[3.0, 0.0]])),
            ("", np.empty((0, 2))),
        ]

        targets = build_teacher_targets("AB", readings)
        np.testing.assert_allclose(targets[:2], [1.0, 0.6])
        self.assertIsNone(targets[2])

