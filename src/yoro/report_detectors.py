"""Adapters for the DBNet and PP-OCRv6-small runs in the project report."""

import cv2
import numpy as np
import pyclipper

from .types import TextBox


def polygon_score(prob, points):
    height, width = prob.shape
    x, y = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    right, bottom = np.minimum(np.ceil(points.max(axis=0)).astype(int), [width - 1, height - 1])
    region = prob[y:bottom + 1, x:right + 1]
    mask = np.zeros(region.shape, np.uint8)
    cv2.fillPoly(mask, [(points - [x, y]).astype(np.int32)], 1)
    return cv2.mean(region, mask)[0]


def expand_polygon(points, ratio):
    area = cv2.contourArea(points)
    if not area:
        return None
    distance = ratio * area / cv2.arcLength(points, True)
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(points.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    paths = offset.Execute(distance)
    return np.asarray(paths[0], np.float32) if len(paths) == 1 else None


def fit_box(points, min_width=5):
    rectangle = cv2.minAreaRect(points)
    if min(rectangle[1]) < min_width:
        return None
    return cv2.boxPoints(rectangle)


class ReportDetector:
    def __init__(self, name, weights):
        self.weights = weights
        self.name = name
        self.modules = {}
        if name == "dbnet":
            import torch
            from .dbnet import DBNet

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.net = DBNet(weights).to(self.device).eval()

    def _dbnet(self, frame):
        import torch

        from .dbnet import prepare_image

        tensor, (h, w) = prepare_image(frame)
        with torch.inference_mode():
            prob = self.net(tensor.to(self.device))[0, :h, :w].cpu().numpy()
        return prob, np.array([w / frame.shape[1], h / frame.shape[0]], np.float32)

    def _ppocr(self, frame):
        import iree.runtime as rt

        h, w = frame.shape[:2]
        width = round(736 * w / h / 32) * 32
        if width not in self.modules:
            path = self.weights / str(width) / "model.vmfb"
            self.modules[width] = rt.load_vm_flatbuffer_file(str(path), driver="cuda")
        image = cv2.resize(frame, (width, 736)).astype(np.float32) / 255
        image -= np.array([0.485, 0.456, 0.406], np.float32)
        image /= np.array([0.229, 0.224, 0.225], np.float32)
        x = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        output = self.modules[width]["PaddlePaddle Graph in PIR mode"](x)
        return output.to_host()[0, 0].copy(), np.array([width / w, 736 / h], np.float32)

    def detect(self, frame, frame_index):
        pp = self.name == "ppocr"
        prob, scale = self._ppocr(frame) if pp else self._dbnet(frame)
        mask = (prob > (0.2 if pp else 0.3)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in (contours[:3000] if pp else contours):
            if pp:
                poly = fit_box(contour, min_width=3)
            else:
                poly = cv2.approxPolyDP(contour, 0.01 * cv2.arcLength(contour, True), True).reshape(-1, 2)
            if poly is None or len(poly) < 4:
                continue
            if polygon_score(prob, poly) < (0.45 if pp else 0.3):
                continue
            expanded = expand_polygon(poly, ratio=1.4 if pp else 1.5)
            if expanded is None:
                continue
            quad = fit_box(expanded)
            if quad is None:
                continue
            pts = quad / scale
            if pp:
                height, width = frame.shape[:2]
                pts = np.clip(np.rint(pts), [0, 0], [width - 1, height - 1])
            left, right = np.split(pts[np.argsort(pts[:, 0], kind="stable")], 2)
            tl, bl = left[np.argsort(left[:, 1])]
            tr, br = right[np.argsort(right[:, 1])]
            corners = tuple((float(x), float(y)) for x, y in (tl, tr, br, bl))
            boxes.append(TextBox(frame_index, corners))
        return boxes
