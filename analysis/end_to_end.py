"""End-to-end scoring of saved detector tracks with YORO's sequence-level metric.

For every held-out video it rebuilds the crops of saved detections
(runs/<source>/<video>/tracks.jsonl), optionally re-links them with the
appearance + Hungarian tracker, reads every crop once with TRBA, and scores
first crop, student recognize-once, PCW and HFP with YORO's PRE_s / REC_s / F
(spotting_eval.py), for all tracks and for tracks with at least
--min-length crops. Also reports the whole-track word recall of
track_evaluation.score_tracks.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_video_tracks import get_annotations  # noqa: E402
from yoro.baselines import first_crop, majority_vote, max_confidence  # noqa: E402
from yoro.crops import crop_from_box  # noqa: E402
from yoro.dataset import FRAME_ID_BASE  # noqa: E402
from yoro.quality import recognize_once  # noqa: E402
from yoro.recognition import recognize_crops  # noqa: E402
from yoro.spotting_eval import SpottingCounts, score_video  # noqa: E402
from yoro.student import load_student  # noqa: E402
from yoro.track_evaluation import score_tracks  # noqa: E402
from yoro.tracking import TrackerConfig, link_crops  # noqa: E402
from yoro.types import TextBox, TextTrack  # noqa: E402


def load_tracks(video_path, saved):
    by_frame = defaultdict(list)
    for row in saved:
        for rec in row["boxes"]:
            by_frame[rec["frame_index"]].append((row["track_id"], TextBox(rec["frame_index"], tuple(map(tuple, rec["corners"])))))
    groups = defaultdict(list)
    cap = cv2.VideoCapture(str(video_path))
    frame_id = FRAME_ID_BASE
    while True:
        ok, image = cap.read()
        if not ok:
            break
        for tid, box in by_frame.get(frame_id, []):
            crop = crop_from_box(image, box)
            if crop is not None:
                groups[tid].append(crop)
        frame_id += 1
    cap.release()
    return [TextTrack(video_path.stem, tid, tuple(c)) for tid, c in groups.items() if c]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=Path("data/icdar2015-video/train"))
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/student.pt"))
    p.add_argument("--tracker", choices=("saved", "appearance"), default="saved")
    p.add_argument("--min-length", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    student, split = load_student(args.checkpoint, torch.device("cpu"))
    policies = {"First crop": first_crop, "Student": None, "PCW": max_confidence, "HFP": majority_vote}
    totals = {(m, k): SpottingCounts() for m in policies for k in ("all", "long")}
    recall = defaultdict(int)
    stats = defaultdict(int)
    for vid in split["held_out_video_ids"]:
        ann, frames, refs = get_annotations(args.data / "annotations" / f"{vid}.xml")
        saved = [json.loads(l) for l in (args.tracks / vid / "tracks.jsonl").read_text().splitlines()]
        tracks = load_tracks(args.data / "videos" / f"{vid}.mp4", saved)
        if args.tracker == "appearance":
            crops = [c for t in tracks for c in t.crops]
            tracks = list(link_crops(vid, crops, config=TrackerConfig()))
        crops = [c for t in tracks for c in t.crops]
        cache = dict(zip(map(id, crops), recognize_crops(crops)))
        recognize = lambda c: cache[id(c)]
        stats["tracks"] += len(tracks)
        stats["crops"] += len(crops)
        stats["single"] += sum(len(t.crops) == 1 for t in tracks)
        stats["long"] += sum(len(t.crops) >= args.min_length for t in tracks)
        for name, pol in policies.items():
            if pol is None:
                preds = {t.track_id: recognize_once(t, recognize, score=student.score) for t in tracks}
            else:
                preds = {t.track_id: pol(t, recognize) for t in tracks}
            totals[name, "all"] += score_video(tracks, preds, ann)
            long = [t for t in tracks if len(t.crops) >= args.min_length]
            totals[name, "long"] += score_video(long, preds, ann)
            r = score_tracks(tracks, ann, frames, refs, {k: v.text for k, v in preds.items()})
            recall[name] += r["correctly_read_tracks"]
            stats[f"ocr_{name}"] += sum(v.ocr_calls for v in preds.values())
        stats["matched_readable"] += r["matched_readable_tracks"]
    out = {"settings": {k: str(v) for k, v in vars(args).items()}, "stats": dict(stats),
           "whole_track_correct": dict(recall),
           "yoro": {f"{m}|{k}": {"recalled": c.recalled, "gt": c.ground_truth, "detected": c.detected,
                                 "PRE": c.precision, "REC": c.recall, "F": c.f_score}
                    for (m, k), c in totals.items()}}
    args.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["stats"]))
    print(json.dumps(out["whole_track_correct"]))
    for k, v in out["yoro"].items():
        print(f"{k:16s} N_r={v['recalled']:4d} N_g={v['gt']} N_d={v['detected']:5d} PRE={v['PRE']:.3f} REC={v['REC']:.3f} F={v['F']:.3f}")


if __name__ == "__main__":
    main()
