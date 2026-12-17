"""Pretrained EAST baseline. Boxes are in the original frame's coordinate system."""

from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np

from .types import TextBox


class EastDetector:
    def __init__(self, weights: Path, size=(320, 320), confidence=0.5, nms=0.4):
        if not weights.is_file():
            raise FileNotFoundError(f"Missing EAST weights: {weights}")
        if len(size) != 2 or any(n < 32 or n % 32 for n in size):
            raise ValueError("EAST input dimensions must be positive multiples of 32")
        if not (0 < confidence < 1 and 0 < nms < 1):
            raise ValueError("EAST confidence and NMS thresholds must be between 0 and 1")
        if weights.suffix.lower() == ".pb" and int(cv2.__version__.split(".")[0]) >= 5:
            raise RuntimeError("OpenCV 5 removed the TensorFlow importer. Use OpenCV 4.x for the EAST .pb graph.")
        self.size = size
        self.model = cv2.dnn_TextDetectionModel_EAST(str(weights))
        self.model.setConfidenceThreshold(confidence)
        self.model.setNMSThreshold(nms)
        self.model.setInputParams(1.0, size, (123.68, 116.78, 103.94), True)

    def detect(self, frame: np.ndarray, frame_index: int) -> tuple[TextBox, ...]:
        height, width = frame.shape[:2]
        net_w, net_h = self.size
        scale = min(net_w / width, net_h / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (net_w - w) // 2, (net_h - h) // 2
        canvas = np.empty((net_h, net_w, 3), dtype=np.uint8)
        canvas[:] = (104, 117, 124)
        canvas[top:top+h, left:left+w] = cv2.resize(frame, (w, h))
        quads, _ = self.model.detect(canvas)
        boxes = []
        for quad in quads:
            # OpenCV returns BL, TL, TR, BR. The shared rectifier expects TL first.
            points = np.asarray(quad, dtype=np.float32).reshape(4, 2)[[1, 2, 3, 0]]
            points -= (left, top)
            points *= (width / w, height / h)
            # Preserve the shape of words crossing the image edge for rectification.
            if (points[:, 0].max() < 0 or points[:, 0].min() >= width
                    or points[:, 1].max() < 0 or points[:, 1].min() >= height):
                continue
            boxes.append(TextBox(frame_index, tuple((float(x), float(y)) for x, y in points)))
        return tuple(boxes)


PROJECT_MODEL = Path(__file__).resolve().parents[2] / "models" / "frozen_east_text_detection.pb"


def default_weights() -> Path:
    """YORO_EAST_MODEL if set, else the frozen graph shipped in models/."""
    configured = os.environ.get("YORO_EAST_MODEL")
    return Path(configured).expanduser() if configured else PROJECT_MODEL


@lru_cache(maxsize=1)
def _load_detector(path: Path) -> EastDetector:
    return EastDetector(path)


def detect_text(frame: bytes, frame_index: int) -> tuple[TextBox, ...]:
    """Detect text in an encoded frame (PNG or JPEG)."""
    if not frame:
        raise ValueError("Expected an encoded frame")
    image = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode frame")
    return _load_detector(default_weights()).detect(image, frame_index)
