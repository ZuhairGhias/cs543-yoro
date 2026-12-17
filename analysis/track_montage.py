"""Draw every crop of a held-out track with its TRBA reading, teacher and student scores."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from yoro.dataset import load_icdar_tracks
from yoro.crops import decode_image

data = json.load(open("results/selection_analysis.json"))
video, track_id, out = sys.argv[1], sys.argv[2], sys.argv[3]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 12
tracks, refs = load_icdar_tracks(Path("data/icdar2015-video"), "train", video_ids=[video])
track = next(t for t in tracks if t.track_id == track_id)
row = next(r for r in data["tracks"] if r["video"] == video and r["track"] == track_id)
c = row["crops"]; n = len(c)
si = max(range(n), key=lambda i: c[i]["student"])
idx = sorted(set(np.linspace(0, n - 1, min(limit, n)).round().astype(int).tolist()) | {si})
tiles = []
for i in idx:
    img = cv2.resize(decode_image(track.crops[i].image), (160, 40), interpolation=cv2.INTER_CUBIC)
    pad = np.full((40 + 46, 168, 3), 255, np.uint8)
    pad[2:42, 4:164] = img
    color = (0, 140, 0) if c[i]["correct"] else (0, 0, 200)
    if i == si:
        cv2.rectangle(pad, (1, 0), (166, 44), (200, 90, 0), 3)
    t = c[i]["teacher"]
    cv2.putText(pad, f"F{c[i]['frame']}  '{c[i]['text'][:12]}'", (4, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(pad, f"s={c[i]['student']:.2f} t={'-' if t is None else f'{t:.2f}'}", (4, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
    tiles.append(pad)
cols = 6
while len(tiles) % cols:
    tiles.append(np.full_like(tiles[0], 255))
grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
cv2.imwrite(out, grid)
print(row["reference"], n, "student pick", si)
