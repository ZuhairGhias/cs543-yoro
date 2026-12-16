"""Quadrilateral helpers shared by detection, tracking, and dataset loading."""

import cv2
import numpy as np

from .types import Quadrilateral, TextBox, WordCrop


def order_quad(points: np.ndarray) -> Quadrilateral:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    ordered = np.stack([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])
    return tuple((float(x), float(y)) for x, y in ordered)  # type: ignore[return-value]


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