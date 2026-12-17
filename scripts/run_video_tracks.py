"""Compare track sources on a video and save the boxes, IDs and optional OCR readings."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.dataset import FRAME_ID_BASE, _reference_text, parse_annotation_xml, rectify_crop
from yoro.east_baseline import EastDetector, default_weights
from yoro.track_evaluation import score_tracks
from yoro.overlap import link_crops
from yoro.types import TextBox, TextTrack, WordCrop


def get_annotations(path):
    items = parse_annotation_xml(path)
    words = defaultdict(list)
    for item in items:
        words[item.track_id].append(item.transcription)
    references = {}
    for track_id, texts in words.items():
        reference = _reference_text(texts)
        if reference is not None:
            references[track_id] = reference
    frames = {int(next(v for k, v in elem.attrib.items() if k.lower() == "id"))
              for elem in ET.parse(path).getroot().iter() if elem.tag.lower() == "frame"}
    return items, frames, references


def extract_tracks(args, gt_items):
    by_frame = defaultdict(list)
    for item in gt_items:
        by_frame[item.frame_index].append(item)
    detector = None
    if args.source == "east":
        detector = EastDetector(args.weights)
    elif args.source == "db-onnx":
        from yoro.db_onnx import DBOnnxDetector
        detector = DBOnnxDetector(args.weights)
    elif args.source in ("dbnet", "ppocr"):
        from yoro.report_detectors import ReportDetector
        detector = ReportDetector(args.source, args.weights)
    by_id, crops = defaultdict(list), []
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index = FRAME_ID_BASE + count
            count += 1
            if detector is None:
                boxes = [(item.track_id, TextBox(index, item.corners)) for item in by_frame[index]]
            else:
                boxes = [(None, box) for box in detector.detect(frame, index)]
            for gt_id, box in boxes:
                image = rectify_crop(frame, box.corners)
                if image is None:
                    continue
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise RuntimeError(f"Crop encoding failed on frame {index}")
                crop = WordCrop(box, encoded.tobytes())
                if args.source == "gt-tracks":
                    by_id[gt_id].append(crop)
                else:
                    crops.append(crop)
    finally:
        capture.release()
    if not count:
        raise ValueError(f"No video frames decoded: {args.video}")
    video_id = args.video.stem.lower()
    if args.source == "gt-tracks":
        tracks = tuple(TextTrack(video_id, key, tuple(group)) for key, group in by_id.items())
    elif args.tracker == "appearance":
        from yoro.tracking import link_crops as associate, TrackerConfig
        tracks = associate(video_id, crops, config=TrackerConfig(max_gap=args.max_gap))
    else:
        tracks = link_crops(video_id, crops, min_iou=args.min_iou, max_gap=args.max_gap)
    return tracks, count


def run(args):
    if args.source.startswith("gt-") and args.annotations is None:
        raise ValueError("--annotations is required for a ground-truth source")
    annotations = get_annotations(args.annotations) if args.annotations else None
    # Pixel-based detectors never receive annotations.
    gt_items = annotations[0] if args.source.startswith("gt-") else ()
    start = perf_counter()
    tracks, frames = extract_tracks(args, gt_items)
    extraction_seconds = perf_counter() - start

    readings = None
    ocr_seconds = None
    if args.student_checkpoint:
        import torch
        from yoro.quality import recognize_once
        from yoro.recognition import load_model, recognize_crop
        from yoro.student import load_student

        student, split = load_student(args.student_checkpoint, torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"))
        if annotations and args.video.stem.lower() not in split["held_out_video_ids"]:
            raise ValueError("For labeled OCR evaluation, use a video in the checkpoint's held-out split")
        load_model()
        start = perf_counter()
        readings = {t.track_id: recognize_once(t, recognize_crop, score=student.score).text
                    for t in tracks}
        ocr_seconds = perf_counter() - start

    summary = dict(video=args.video.stem, source=args.source, frames=frames,
                   tracker=args.tracker if args.source != "gt-tracks" else "annotated",
                   predicted_tracks=len(tracks), extraction_tracking_seconds=round(extraction_seconds, 3),
                   selector_ocr_seconds=round(ocr_seconds, 3) if ocr_seconds is not None else None,
                   ocr_calls=len(readings) if readings is not None else None,
                   min_iou=args.min_iou if args.tracker == "overlap" else None, max_gap=args.max_gap,
                   detector_weights=str(args.weights) if args.weights else None,
                   east_weights=str(args.weights) if args.source == "east" else None,
                   student_checkpoint=str(args.student_checkpoint) if args.student_checkpoint else None)
    if annotations:
        items, labeled_frames, references = annotations
        if any(index < FRAME_ID_BASE or index >= FRAME_ID_BASE + frames for index in labeled_frames):
            raise ValueError("Annotation frame IDs are outside the decoded video")
        summary.update(score_tracks(tracks, items, labeled_frames, references, readings))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "tracks.jsonl").open("w", encoding="utf-8") as out:
        for track in tracks:
            row = dict(video_id=track.video_id, track_id=track.track_id,
                       boxes=[asdict(c.box) for c in track.crops])
            if readings is not None:
                row["text"] = readings[track.track_id]
            print(json.dumps(row), file=out)
    report = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--annotations", type=Path, help="Matching ICDAR XML for GT inputs or evaluation")
    parser.add_argument("--source", choices=["east", "db-onnx", "dbnet", "ppocr", "gt-boxes", "gt-tracks"], default="east")
    parser.add_argument("--tracker", choices=("overlap", "appearance"), default="overlap")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--student-checkpoint", type=Path, help="Optionally run the learned one-call policy")
    parser.add_argument("--min-iou", type=float, default=0.3, help="Minimum overlap to link two boxes")
    parser.add_argument("--max-gap", type=int, default=2, help="Number of missing frames a track can bridge")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for this run")
    args = parser.parse_args()
    if args.source in ("dbnet", "ppocr") and args.weights is None:
        parser.error("DBNet/PP-OCR require --weights")
    if args.source == "db-onnx" and args.weights is None:
        args.weights = Path(__file__).resolve().parents[1] / "models" / "DB_IC15_resnet18.onnx"
    if args.source == "east" and args.weights is None:
        args.weights = default_weights()
    cv2.setNumThreads(4)
    run(args)


if __name__ == "__main__":
    main()
