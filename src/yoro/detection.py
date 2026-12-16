"""EAST text detection (OpenCV DNN backend; no PyTorch needed).

Set YORO_EAST_MODEL to the path of the frozen EAST graph
(frozen_east_text_detection.pb, the model OpenCV's text-detection sample uses).
"""

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .crops import crop_from_box, decode_image, order_quad
from .types import TextBox, WordCrop

MODEL_ENV = "YORO_EAST_MODEL"
PROJECT_MODEL = Path(__file__).resolve().parents[2] / "models" / "frozen_east_text_detection.pb"
MEAN = (123.68, 116.78, 103.94)
CONF_THRESHOLD = 0.5  # YORO uses 0.5 for the mask threshold
NMS_THRESHOLD = 0.2  # YORO section 5.2
LONG_SIDE = 640  # EAST needs input sizes that are multiples of 32


@lru_cache(maxsize=1)
def _model(path: str) -> "cv2.dnn_TextDetectionModel_EAST":
    if not Path(path).is_file():
        raise FileNotFoundError(f"EAST weights not found at {path}. Set {MODEL_ENV}.")
    if Path(path).suffix.lower() == ".pb" and int(cv2.__version__.split(".")[0]) >= 5:
        raise RuntimeError("OpenCV 5 requires ONNX EAST weights. Set YORO_EAST_MODEL to the ONNX file.")
    model = cv2.dnn_TextDetectionModel_EAST(path)
    model.setConfidenceThreshold(CONF_THRESHOLD)
    model.setNMSThreshold(NMS_THRESHOLD)
    return model


def _input_size(width: int, height: int) -> tuple[int, int]:
    scale = LONG_SIDE / max(width, height)
    snap = lambda v: max(32, int(round(v * scale / 32)) * 32)
    return snap(width), snap(height)


def detect_text(frame: bytes, frame_index: int) -> tuple[TextBox, ...]:
    """Detect words in an encoded frame; corners are in source-frame pixels."""
    image = decode_image(frame)
    return detect_boxes(image, frame_index)


def detect_boxes(image: np.ndarray, frame_index: int) -> tuple[TextBox, ...]:
    configured = os.environ.get(MODEL_ENV)
    path = Path(configured).expanduser() if configured else PROJECT_MODEL
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    if path.suffix.lower() == ".onnx":
        # The OpenCV ONNX export has fixed 320x320 input dimensions.
        from .east_baseline import _load_detector
        return _load_detector(path).detect(image, frame_index)
    model = _model(str(path))
    h, w = image.shape[:2]
    model.setInputParams(1.0, _input_size(w, h), MEAN, True)
    # OpenCV rescales vertices back to the frame passed in.
    quads, _confidences = model.detect(image)
    boxes = []
    for quad in quads:
        pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        pts[:, 0] = pts[:, 0].clip(0, w - 1)
        pts[:, 1] = pts[:, 1].clip(0, h - 1)
        boxes.append(TextBox(frame_index, order_quad(pts)))
    return tuple(boxes)


def detect_crops(frame: bytes, frame_index: int) -> tuple[WordCrop, ...]:
    """Detect words and return rectified crops, ready for tracking.link_crops."""
    image = decode_image(frame)
    crops = (crop_from_box(image, b) for b in detect_boxes(image, frame_index))
    return tuple(c for c in crops if c is not None)
