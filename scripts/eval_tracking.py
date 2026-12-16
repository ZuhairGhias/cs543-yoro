"""Check how well tracking.link_crops reproduces annotated ICDAR 2015 tracks.

Works on the raw download folder (Video_X.mp4 + Video_X_GT.xml side by side) or
on the layout written by prepare_icdar_video.py (videos/ and annotations/).

    uv run python scripts/eval_tracking.py --data-dir "C:/.../ch3_train"
    uv run python scripts/eval_tracking.py --data-dir ... --videos Video_2_1_2 --details
    uv run python scripts/eval_tracking.py --data-dir ... --sweep
    uv run python scripts/eval_tracking.py --data-dir ... --videos Video_2_1_2 --render-dir out
"""

import argparse
import itertools
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.crops import crop_from_box  # noqa: E402
from yoro.tracking import TrackerConfig, handcrafted_embedding, link_crops  # noqa: E402
from yoro.types import TextBox  # noqa: E402

DONT_CARE = {"", "###", "##DONT#CARE##"}
FRAME_ID_BASE = 1  # ICDAR XML frame IDs start at 1


def find_videos(data_dir: Path):
    if (data_dir / "annotations").is_dir():
        for xml in sorted((data_dir / "annotations").glob("*.xml")):
            yield xml.stem, data_dir / "videos" / f"{xml.stem}.mp4", xml
    else:
        for xml in sorted(data_dir.glob("*_GT.xml")):
            stem = xml.name[: -len("_GT.xml")]
            yield stem, data_dir / f"{stem}.mp4", xml


def parse_xml(path: Path):
    """frame ID -> [(track_id, corners, transcription)]"""
    frames = defaultdict(list)
    for frame in ET.parse(path).getroot().iter():
        if frame.tag.lower() != "frame":
            continue
        fid = int(frame.attrib["ID"])
        for obj in frame:
            if obj.tag.lower() != "object":
                continue
            pts = [(float(p.attrib["x"]), float(p.attrib["y"])) for p in obj if p.tag.lower() == "point"]
            if len(pts) == 4:
                frames[fid].append((obj.attrib["ID"], tuple(pts), obj.attrib.get("Transcription", "")))
    return frames


def build_crops(video_path: Path, frames):
    """Decode sequentially, crop right away (so we never hold whole frames)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video_path}")
    crops, gt, skipped = [], {}, 0
    fid, last = FRAME_ID_BASE, max(frames, default=0)
    while fid <= last:
        ok, image = cap.read()
        if not ok:
            print(f"  warning: video ended at frame {fid - 1}, annotations go to {last}")
            break
        for track_id, corners, _ in frames.get(fid, ()):
            xs, ys = zip(*corners)
            if max(xs) - min(xs) < 3 or max(ys) - min(ys) < 3:
                skipped += 1
                continue
            try:
                crop = crop_from_box(image, TextBox(fid, corners))
            except cv2.error:
                crop = None
            if crop is None:
                skipped += 1
                continue
            crops.append(crop)
            gt[crop.box] = track_id
        fid += 1
    cap.release()
    return crops, gt, skipped


def runs(pairs):
    """[(frame, label)] -> 'label:first-last, ...' for readable diagnostics."""
    out = []
    for frame, label in sorted(pairs):
        if out and out[-1][0] == label and frame - out[-1][2] <= 3:
            out[-1][2] = frame
        else:
            out.append([label, frame, frame])
    return ", ".join(f"{l}:{a}-{b}" for l, a, b in out)


def score(video, tracks, gt, readable, details):
    c = Counter(crops=sum(len(t.crops) for t in tracks), pred_tracks=len(tracks))
    gt_to_pred = defaultdict(list)  # gt id -> [(frame, pred id)]
    for t in tracks:
        ids = Counter(gt[k.box] for k in t.crops)
        c["pure_crops"] += ids.most_common(1)[0][1]
        if len(ids) > 1:
            c["mixed_pred"] += 1
            if details:
                print(f"  [{video}] pred {t.track_id} mixes GT IDs: "
                      f"{runs([(k.box.frame_index, gt[k.box]) for k in t.crops])}")
        for k in t.crops:
            gt_to_pred[gt[k.box]].append((k.box.frame_index, t.track_id))
    for g, pairs in gt_to_pred.items():
        preds = Counter(p for _, p in pairs)
        intact = preds.most_common(1)[0][1] / len(pairs) >= 0.9
        for name, keep in (("all", True), ("read", g in readable)):
            if keep:
                c[f"{name}_gt"] += 1
                c[f"{name}_frags"] += len(preds)
                c[f"{name}_intact"] += intact
        if details and len(preds) > 1:
            print(f"  [{video}] GT {g}{' (readable)' if g in readable else ''} split: {runs(pairs)}")
    return c


def report(c):
    d = lambda k: max(c[k], 1)
    return (f"pred {c['pred_tracks']} (mixed-GT {c['mixed_pred']}) | purity {c['pure_crops']/d('crops'):.1%} | "
            f"GT all {c['all_gt']}: {c['all_frags']/d('all_gt'):.2f} frags, {c['all_intact']/d('all_gt'):.0%} intact | "
            f"GT readable {c['read_gt']}: {c['read_frags']/d('read_gt'):.2f} frags, {c['read_intact']/d('read_gt'):.0%} intact")


def render(video_path, tracks, gt, out_path):
    pred = {k.box: t.track_id for t in tracks for k in t.crops}
    by_frame = defaultdict(list)
    for box, pid in pred.items():
        by_frame[box.frame_index].append((box, pid))
    cap = cv2.VideoCapture(str(video_path))
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(5) or 10, (w, h))
    fid = FRAME_ID_BASE
    while True:
        ok, img = cap.read()
        if not ok:
            break
        for box, pid in by_frame.get(fid, ()):
            color = tuple(int(x) for x in np.random.default_rng(int(pid)).integers(60, 255, 3))
            pts = np.array(box.corners, np.int32)
            cv2.polylines(img, [pts], True, color, 2)
            cv2.putText(img, f"P{pid}/G{gt[box]}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        out.write(img)
        fid += 1
    out.release()
    cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--videos", nargs="+", help="video stems, e.g. Video_2_1_2 (default: all)")
    p.add_argument("--details", action="store_true", help="print every split / mixed track")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--render-dir", type=Path, help="write mp4s with P<pred>/G<gt> labels")
    a = p.parse_args()

    wanted = {v.lower() for v in a.videos} if a.videos else None
    cache = {}
    embed = lambda crop: cache.setdefault(crop.box, handcrafted_embedding(crop))
    data = {}
    for stem, vpath, xpath in find_videos(a.data_dir):
        if wanted and stem.lower() not in wanted:
            continue
        frames = parse_xml(xpath)
        crops, gt, skipped = build_crops(vpath, frames)
        readable = {tid for objs in frames.values() for tid, _, tr in objs if tr not in DONT_CARE}
        data[stem] = (vpath, crops, gt, readable)
        print(f"{stem}: {len(crops)} crops, {len({*gt.values()})} GT tracks "
              f"({len(readable)} readable), {skipped} degenerate boxes skipped")
    if not data:
        sys.exit("No videos found; check --data-dir / --videos.")

    base = TrackerConfig()
    configs = [replace(base, max_appearance_distance=d, max_gap=g)
               for d, g in itertools.product((0.2, 0.3, 0.5, 0.7), (0, 2, 5))] if a.sweep else [base]
    for cfg in configs:
        total = Counter()
        for stem, (vpath, crops, gt, readable) in data.items():
            tracks = link_crops(stem, crops, embed, cfg)
            total += score(stem, tracks, gt, readable, a.details and not a.sweep)
            if a.render_dir and not a.sweep:
                a.render_dir.mkdir(parents=True, exist_ok=True)
                render(vpath, tracks, gt, a.render_dir / f"{stem}_tracks.mp4")
        print(f"dist<={cfg.max_appearance_distance} gap={cfg.max_gap}: {report(total)}")


if __name__ == "__main__":
    main()