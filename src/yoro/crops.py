"""Quadrilateral helpers shared by detection, tracking, and dataset loading."""

import cv2
import numpy as np

from .types import Quadrilateral, TextBox, WordCrop


def order_quad(points: np.ndarray) -> Quadrilateral:
    """Order 4 points clockwise (image coordinates), starting at the top-left.

    About half of the readable ICDAR 2015 video boxes list their corners
    counter-clockwise, and a few list them in crossing order. Warping those
    as given produces mirrored or transposed word crops, so every
    quadrilateral is put in this order before it is rectified. Sorting by
    angle around the centroid gives a simple clockwise polygon; the start is
    the corner with the smallest x + y.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles, kind="stable")]  # increasing angle = clockwise, y down
    pts = np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)
    return tuple((float(x), float(y)) for x, y in pts)  # type: ignore[return-value]


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes.")
    return image


def crop_from_box(image: np.ndarray, box: TextBox) -> WordCrop | None:
    """Build a WordCrop exactly as dataset.load_icdar_tracks does (shared rectifier)."""
    from .dataset import _encode_png, rectify_crop

    warped = rectify_crop(image, box.corners)
    return None if warped is None else WordCrop(box, _encode_png(warped))