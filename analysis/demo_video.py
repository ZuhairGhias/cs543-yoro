"""Render a demo video: saved detector tracks, colored by ID, labeled with the
student's recognize-once reading (and HFP's reading when it differs)."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "scripts"))
from end_to_end import load_tracks
from yoro.baselines import majority_vote
from yoro.quality import recognize_once
from yoro.recognition import recognize_crops
from yoro.student import load_student
from yoro.dataset import FRAME_ID_BASE

p = argparse.ArgumentParser()
p.add_argument("--video", required=True); p.add_argument("--tracks", type=Path, required=True)
p.add_argument("--min-length", type=int, default=3); p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
student, _ = load_student(ROOT / "checkpoints/student.pt", torch.device("cpu"))
vpath = ROOT / f"data/icdar2015-video/train/videos/{a.video}.mp4"
tracks = [t for t in load_tracks(vpath, [json.loads(l) for l in (a.tracks / a.video / "tracks.jsonl").read_text().splitlines()]) if len(t.crops) >= a.min_length]
crops = [c for t in tracks for c in t.crops]
cache = dict(zip(map(id, crops), recognize_crops(crops))); rec = lambda c: cache[id(c)]
info, boxes = {}, defaultdict(list)
for t in tracks:
    once = recognize_once(t, rec, score=student.score); vote = majority_vote(t, rec)
    info[t.track_id] = (once.text or "", vote.text or "", once.selected.box.frame_index)
    for c in t.crops:
        boxes[c.box.frame_index].append((t.track_id, c.box.corners))
rng = np.random.default_rng(0); colors = {}
cap = cv2.VideoCapture(str(vpath)); fps = cap.get(cv2.CAP_PROP_FPS) or 25
w, h = int(cap.get(3)), int(cap.get(4))
out = cv2.VideoWriter(str(a.output), cv2.VideoWriter_fourcc(*"mp4v"), fps / 2, (w, h))
f = FRAME_ID_BASE
while True:
    ok, img = cap.read()
    if not ok: break
    for tid, corners in boxes.get(f, []):
        col = colors.setdefault(tid, tuple(int(x) for x in rng.integers(60, 255, 3)))
        pts = np.array(corners, np.int32)
        sel = info[tid][2] == f
        cv2.polylines(img, [pts], True, col, 4 if sel else 2)
        label = info[tid][0] + (f" (vote: {info[tid][1]})" if info[tid][1] != info[tid][0] else "")
        x, y = int(pts[:, 0].min()), max(18, int(pts[:, 1].min()) - 6)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, h - 34), (w, h), (20, 20, 20), -1)
    cv2.putText(img, f"{a.video}  frame {f}  |  DB detections + IoU tracker (tracks >= {a.min_length} crops)  |  label = student recognize-once reading; thick box = selected crop", (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    out.write(img); f += 1
out.release(); cap.release()
print(len(tracks), "tracks")
