"""Run EAST + tracker on a raw video; optionally score detections against ICDAR XML.

    uv run python scripts/run_east_tracking.py --video ".../Video_2_1_2.mp4" \
        --xml ".../Video_2_1_2_GT.xml" --render out/east_tracks.mp4

Needs the EAST weights (see YORO_EAST_MODEL in src/yoro/detection.py).
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_tracking import DONT_CARE, FRAME_ID_BASE, parse_xml  # noqa: E402
from yoro import detection  # noqa: E402
from yoro.crops import crop_from_box  # noqa: E402
from yoro.tracking import link_crops  # noqa: E402


def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def bounds(corners):
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


def run(video: Path, xml: Path | None, render: Path | None, max_frames: int | None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video}")
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 10
    out = cv2.VideoWriter(str(render), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if render else None
    gt = parse_xml(xml) if xml else {}

    crops, frames_seen = [], []
    hits = readable_total = det_total = det_hits = 0
    fid = FRAME_ID_BASE
    while max_frames is None or fid - FRAME_ID_BASE < max_frames:
        ok, image = cap.read()
        if not ok:
            break
        boxes = detection.detect_boxes(image, fid)
        for box in boxes:
            crop = crop_from_box(image, box)
            if crop is not None:
                crops.append(crop)
        frames_seen.append((fid, image if out else None, boxes))
        if gt:
            truth = gt.get(fid, [])
            det_b = [bounds(b.corners) for b in boxes]
            for _, corners, text in truth:
                if text not in DONT_CARE:
                    readable_total += 1
                    hits += any(iou(bounds(corners), d) >= 0.5 for d in det_b)
            gt_b = [bounds(c) for _, c, _ in truth]
            det_total += len(det_b)
            det_hits += sum(any(iou(d, g) >= 0.5 for g in gt_b) for d in det_b)
        fid += 1
    cap.release()

    tracks = link_crops(video.stem, crops)
    print(f"{len(frames_seen)} frames, {len(crops)} detections, {len(tracks)} tracks "
          f"({sum(len(t.crops) >= 5 for t in tracks)} with >=5 crops)")
    if gt:
        print(f"detection recall on readable GT boxes (IoU>=0.5): {hits / max(readable_total, 1):.1%} "
              f"({hits}/{readable_total}); precision vs all annotated boxes: "
              f"{det_hits / max(det_total, 1):.1%} ({det_hits}/{det_total})")
    if out:
        by_frame = defaultdict(list)
        for t in tracks:
            for c in t.crops:
                by_frame[c.box.frame_index].append((c.box, t.track_id))
        for frame_id, image, _ in frames_seen:
            for box, tid in by_frame.get(frame_id, ()):
                color = tuple(int(x) for x in np.random.default_rng(int(tid)).integers(60, 255, 3))
                pts = np.array(box.corners, np.int32)
                cv2.polylines(image, [pts], True, color, 2)
                cv2.putText(image, f"T{tid}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            out.write(image)
        out.release()
        print(f"wrote {render}")
    return tracks


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--xml", type=Path, help="ICDAR GT xml, enables detection recall/precision")
    p.add_argument("--render", type=Path)
    p.add_argument("--max-frames", type=int)
    a = p.parse_args()
    if a.render:
        a.render.parent.mkdir(parents=True, exist_ok=True)
    run(a.video, a.xml, a.render, a.max_frames)


if __name__ == "__main__":
    main()