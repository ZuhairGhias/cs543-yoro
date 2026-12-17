"""Offline analysis of crop-selection policies on the held-out annotated tracks.

Reads every held-out crop once with TRBA (with decoder features), scores it
with the student, and then evaluates many single-crop policies from the same
cached readings: first/middle/last crop, random crop (expected accuracy),
largest box, sharpest crop (variance of the Laplacian), the student, the
teacher score computed with the reference (an oracle for the student's
target), PCW, HFP and an oracle that picks any correctly read crop.

    python analysis/selection_analysis.py --checkpoint checkpoints/student.pt \
        --output results/selection_analysis.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.baselines import normalize_text  # noqa: E402
from yoro.crops import decode_image  # noqa: E402
from yoro.dataset import load_icdar_qualities, load_icdar_tracks  # noqa: E402
from yoro.recognition import load_model, recognize_crop, recognize_with_features  # noqa: E402
from yoro.student import crop_tensor, load_student  # noqa: E402
from yoro.teacher import build_teacher_targets  # noqa: E402


def box_area(crop):
    p = np.asarray(crop.box.corners, dtype=np.float32)
    return abs(cv2.contourArea(cv2.convexHull(p)))


def sharpness(crop):
    gray = cv2.cvtColor(decode_image(crop.image), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", type=Path, default=Path("data/icdar2015-video"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/student.pt"))
    parser.add_argument("--extra-checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=Path("results/selection_analysis.json"))
    args = parser.parse_args()

    device = torch.device("cpu")
    student, split = load_student(args.checkpoint, device)
    extras = {p.stem: load_student(p, device)[0] for p in args.extra_checkpoints}
    tracks, refs = load_icdar_tracks(args.dataset_root, split["split"],
                                     video_ids=split["held_out_video_ids"])
    qualities = load_icdar_qualities(args.dataset_root, split["split"])
    load_model()

    rows = []
    for track in tracks:
        ref = refs[track.video_id, track.track_id]
        readings = recognize_with_features(track.crops)
        teacher = build_teacher_targets(ref, [(r.result.text, r.char_features) for r in readings])
        with torch.inference_mode():
            batch = torch.stack([crop_tensor(c) for c in track.crops])
            s = student(batch).tolist()
            extra_scores = {k: m(batch).tolist() for k, m in extras.items()}
        crops = []
        for i, (crop, r) in enumerate(zip(track.crops, readings)):
            crops.append({
                "frame": crop.box.frame_index,
                "text": normalize_text(r.result.text),
                "correct": normalize_text(r.result.text) == normalize_text(ref),
                "char_mean": (float(np.mean(r.result.char_mean)) if r.result.char_mean is not None else None),
                "student": s[i],
                **{f"student_{k}": v[i] for k, v in extra_scores.items()},
                "teacher": teacher[i],
                "area": box_area(crop),
                "sharpness": sharpness(crop),
                "width": decode_image(crop.image).shape[1],
                "quality": qualities.get((track.video_id, track.track_id, crop.box.frame_index), ""),
            })
        rows.append({"video": track.video_id, "track": track.track_id, "reference": ref,
                     "crops": crops})

    # Timing on CPU: student scoring vs one TRBA call, per crop.
    sample = [c for t in tracks for c in t.crops][:200]
    start = time.perf_counter()
    for c in sample:
        student.score(c)
    student_ms = 1000 * (time.perf_counter() - start) / len(sample)
    start = time.perf_counter()
    for c in sample:
        recognize_crop(c)
    ocr_ms = 1000 * (time.perf_counter() - start) / len(sample)

    out = {"split": split, "timing_ms_per_crop_cpu": {"student": student_ms, "trba": ocr_ms},
           "tracks": rows}
    args.output.write_text(json.dumps(out) + "\n")
    print(json.dumps(out["timing_ms_per_crop_cpu"]))


if __name__ == "__main__":
    main()
