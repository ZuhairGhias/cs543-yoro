"""DB (Differentiable Binarization) detector through OpenCV DNN.

Uses the ICDAR 2015 ResNet-18 ONNX export distributed with OpenCV's
text-detection sample (``DB_IC15_resnet18.onnx``). This needs no PyTorch or
MMOCR checkpoint, so it runs on a CPU-only machine. Settings follow the
OpenCV sample for the IC15 model.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .crops import order_quad
from .types import TextBox

MEAN = (122.67891434, 116.66876762, 104.00698793)
BINARY_THRESHOLD = 0.3
POLYGON_THRESHOLD = 0.5
MAX_CANDIDATES = 200
UNCLIP_RATIO = 2.0
LONG_SIDE = 1280  # input sizes must be multiples of 32


def _input_size(width: int, height: int) -> tuple[int, int]:
    scale = LONG_SIDE / max(width, height)
    snap = lambda v: max(32, int(round(v * scale / 32)) * 32)
    return snap(width), snap(height)


class DBOnnxDetector:
    def __init__(self, weights: Path):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Missing DB weights: {weights}")
        self.model = cv2.dnn.TextDetectionModel_DB(str(weights))
        self.model.setBinaryThreshold(BINARY_THRESHOLD)
        self.model.setPolygonThreshold(POLYGON_THRESHOLD)
        self.model.setMaxCandidates(MAX_CANDIDATES)
        self.model.setUnclipRatio(UNCLIP_RATIO)
        self.size = None

    def detect(self, frame: np.ndarray, frame_index: int) -> tuple[TextBox, ...]:
        h, w = frame.shape[:2]
        size = _input_size(w, h)
        if size != self.size:
            self.model.setInputParams(1.0 / 255.0, size, MEAN)
            self.size = size
        quads, _ = self.model.detect(frame)  # vertices in source-frame pixels
        boxes = []
        for quad in quads:
            pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
            if len(pts) != 4:
                pts = cv2.boxPoints(cv2.minAreaRect(pts))
            boxes.append(TextBox(frame_index, order_quad(pts)))
        return tuple(boxes)


@lru_cache(maxsize=1)
def load_detector(path: Path) -> DBOnnxDetector:
    return DBOnnxDetector(path)
