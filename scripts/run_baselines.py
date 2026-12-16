"""Run OCR baselines and optionally evaluate a student crop scorer.

Example::

    uv run --locked --extra ocr python scripts/run_baselines.py \
        --dataset-root data/icdar2015-video --split train --held-out 5

Without a checkpoint, held-out videos are the last N video IDs in sorted order
unless listed with --held-out-ids. The chosen IDs are written to a JSON file.
With a checkpoint, every policy uses that checkpoint's saved held-out videos.
"""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.baselines import first_crop, majority_vote  # noqa: E402
from yoro.dataset import list_video_ids, load_icdar_tracks  # noqa: E402
from yoro.evaluation import evaluate  # noqa: E402
from yoro.quality import recognize_once  # noqa: E402
from yoro.recognition import MODEL_NAME, load_model, recognize_crop  # noqa: E402
from yoro.student import load_student  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", type=Path, default=Path("data/icdar2015-video"))
    parser.add_argument("--split", help="dataset split (default: train)")
    parser.add_argument("--student-checkpoint", type=Path,
                        help="also evaluate the student on its saved held-out videos")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--held-out", type=int, help="number of held-out videos (default: 5)")
    group.add_argument("--held-out-ids", nargs="+", help="explicit held-out video IDs")
    parser.add_argument("--split-file", type=Path, default=Path("results/held_out_videos.json"))
    args = parser.parse_args()

    policies = [("First crop", first_crop), ("Majority vote", majority_vote)]
    if args.student_checkpoint:
        if args.held_out is not None or args.held_out_ids:
            parser.error("The checkpoint already specifies its held-out videos")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        student, split = load_student(args.student_checkpoint, device)
        split_name = split["split"]
        if args.split and args.split != split_name:
            parser.error(f"The checkpoint was trained with dataset split {split_name}")
        held_out = split["held_out_video_ids"]
        test, test_refs = load_icdar_tracks(args.dataset_root, split_name, video_ids=held_out)
        missing = set(held_out) - {track.video_id for track in test}
        if missing:
            parser.error(f"No evaluable tracks for held-out videos: {sorted(missing)}")
        policies.append(("Student recognize-once", partial(recognize_once, score=student.score)))
    else:
        split_name = args.split or "train"
        count = args.held_out if args.held_out is not None else 5
        if count < 1:
            parser.error("--held-out must be positive")
        videos = list_video_ids(args.dataset_root, split_name)
        held_out = (
            sorted(v.lower() for v in args.held_out_ids)
            if args.held_out_ids
            else videos[-count:]
        )
        unknown = set(held_out) - set(videos)
        if unknown:
            parser.error(f"Unknown video IDs: {sorted(unknown)}")

        test, test_refs = load_icdar_tracks(args.dataset_root, split_name, video_ids=held_out)
        args.split_file.parent.mkdir(parents=True, exist_ok=True)
        args.split_file.write_text(
            json.dumps(
                {
                    "split": split_name,
                    "held_out_video_ids": held_out,
                    "train_video_ids": [v for v in videos if v not in held_out],
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Saved the video split to {args.split_file}")

    crops = sum(len(t.crops) for t in test)
    print(f"{split_name}: {len(held_out)} held-out videos, {len(test)} tracks, {crops} crops")
    print(f"OCR model: {MODEL_NAME}")

    load_model()  # load weights before timing the policies

    for name, policy in policies:
        start = time.perf_counter()
        metrics = evaluate(test, test_refs, recognize_crop, policy)
        seconds = time.perf_counter() - start
        print(
            f"{name}: word accuracy {metrics.word_accuracy:.1%} "
            f"({metrics.track_count} tracks); OCR calls per track "
            f"{metrics.ocr_calls_per_track:.1f}; {seconds:.1f} s"
        )


if __name__ == "__main__":
    main()
