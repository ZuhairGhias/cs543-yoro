import unittest

import cv2
import numpy as np

from yoro.crops import order_quad
from yoro.dataset import rectify_crop

SQUARE = ((10.0, 10.0), (50.0, 10.0), (50.0, 30.0), (10.0, 30.0))


class CornerOrderTests(unittest.TestCase):
    def test_counter_clockwise_and_crossed_orders_are_fixed(self):
        tl, tr, br, bl = SQUARE
        for order in [(tl, tr, bl, br), (tr, tl, bl, br), (bl, br, tr, tl),
                      (tl, bl, br, tr), (br, bl, tl, tr)]:
            self.assertEqual(order_quad(order), SQUARE)

    def test_rectified_crop_does_not_depend_on_corner_order(self):
        frame = np.zeros((60, 80, 3), np.uint8)
        cv2.putText(frame, "AB", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tl, tr, br, bl = SQUARE
        expected = rectify_crop(frame, SQUARE)
        # Counter-clockwise from the top-left (common in ICDAR) and mirrored.
        for order in [(tl, bl, br, tr), (tr, tl, bl, br)]:
            np.testing.assert_array_equal(rectify_crop(frame, order), expected)


if __name__ == "__main__":
    unittest.main()
