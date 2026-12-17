"""Compare single-crop TRBA with voting on saved video detections."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import torch

from run_video_tracks import get_annotations
from yoro.baselines import majority_vote, normalize_text
from yoro.crops import crop_from_box
from yoro.dataset import FRAME_ID_BASE
from yoro.quality import recognize_once
from yoro.recognition import recognize_crop, recognize_crops
from yoro.student import load_student
from yoro.track_evaluation import match_frame, score_tracks
from yoro.types import TextBox, TextTrack


def reconstruct(video, saved, annotations, references, annotated_ids):
    by_frame = defaultdict(dict)
    groups = {}
    for row in saved:
        tid = row.get("track_id", row.get("track"))
        if tid is None or tid in groups:
            raise ValueError("Expected a unique track ID on every row")
        groups[tid] = []
        for record in row["boxes"]:
            frame = record["frame_index"]
            if tid in by_frame[frame]:
                raise ValueError(f"Duplicate frame {frame} in track {tid}")
            by_frame[frame][tid] = TextBox(frame, record["corners"])

    truth = defaultdict(list)
    if annotated_ids:
        groups = defaultdict(list)
        for item in annotations:
            truth[item.frame_index].append(item)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    frame_id = FRAME_ID_BASE
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            boxes = by_frame.pop(frame_id, {})
            if annotated_ids:
                pairs = match_frame(truth[frame_id], boxes.items())
                links = [(g, t) for g, t in pairs if g in references]
            else:
                links = [(t, t) for t in boxes]
            for key, tid in links:
                crop = crop_from_box(image, boxes[tid])
                if crop is None:
                    raise ValueError(f"Degenerate box in {video.stem} frame {frame_id}")
                groups[key].append(crop)
            frame_id += 1
    finally:
        cap.release()
    if by_frame or frame_id == FRAME_ID_BASE:
        raise ValueError(f"Video and saved box frame ranges disagree for {video}")
    return [TextTrack(video.stem, tid, tuple(crops)) for tid, crops in groups.items() if crops]


def compare(tracks, student, batched, repeat):
    results = []
    for index, track in enumerate(tracks):
        row = {"track": track.track_id, "crops": len(track.crops)}
        methods = ["scorer", "voting"]
        if (index + repeat) % 2:
            methods.reverse()
        for method in methods:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = perf_counter()
            if method == "scorer":
                pred = recognize_once(track, recognize_crop, score=student.score)
            elif batched:
                readings = iter(recognize_crops(track.crops))
                pred = majority_vote(track, lambda _: next(readings))
            else:
                pred = majority_vote(track, recognize_crop)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            row[method] = {"text": pred.text, "seconds": perf_counter() - start,
                           "ocr_inputs": pred.ocr_calls}
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/icdar2015-video/train"))
    parser.add_argument("--tracks", type=Path, required=True, help="Parent of VIDEO/tracks.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/student.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotated-ids", action="store_true")
    parser.add_argument("--batched", action="store_true", help="Batch OCR within each voting track")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--video", help="Limit to one held-out video ID")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, split = load_student(args.checkpoint, device)
    videos = split["held_out_video_ids"]
    if args.video and args.video not in videos:
        parser.error("Choose a held-out video from the checkpoint")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    inputs = []
    for vid in ([args.video] if args.video else videos):
        annotations, frames, refs = get_annotations(args.data / "annotations" / f"{vid}.xml")
        path = args.tracks / vid / "tracks.jsonl"
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        if any(r.get("video_id", vid) != vid for r in saved):
            raise ValueError(f"Incorrect video ID in {path}")
        tracks = reconstruct(args.data / "videos" / f"{vid}.mp4", saved,
                             annotations, refs, args.annotated_ids)
        inputs.append((vid, tracks, annotations, frames, refs))

    warm = [t for _, tracks, *_ in inputs for t in tracks][:8]
    compare(warm, student, args.batched, 0)
    output = {"settings": vars(args), "device": str(device), "runs": []}
    for repeat in range(args.repeats):
        records = {}
        for vid, tracks, annotations, frames, refs in inputs:
            rows = compare(tracks, student, args.batched, repeat)
            metrics = {}
            for method in ("scorer", "voting"):
                readings = {r["track"]: r[method]["text"] for r in rows}
                if args.annotated_ids:
                    correct = sum(text == normalize_text(refs[key]) for key, text in readings.items())
                else:
                    score = score_tracks(tracks, annotations, frames, refs, readings)
                    correct = score["correctly_read_tracks"]
                metrics[method] = {"correct": correct,
                                   "seconds": sum(r[method]["seconds"] for r in rows),
                                   "ocr_inputs": sum(r[method]["ocr_inputs"] for r in rows)}
            records[vid] = {"references": len(refs), "metrics": metrics, "tracks": rows}
        totals = {m: {k: sum(v["metrics"][m][k] for v in records.values())
                      for k in ("correct", "seconds", "ocr_inputs")} for m in ("scorer", "voting")}
        totals["references"] = sum(v["references"] for v in records.values())
        print(json.dumps(totals), flush=True)
        output["runs"].append({"totals": totals, "videos": records})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, default=str, indent=2)


if __name__ == "__main__":
    main()
