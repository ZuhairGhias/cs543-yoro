"""Run first-crop OCR and majority voting on held-out ICDAR 2015 video tracks.

Example::

    uv run --locked --extra ocr python scripts/run_baselines.py \
        --dataset-root data/icdar2015-video --split train --held-out 5

Held-out videos are the last N video IDs in sorted order unless they are
listed with --held-out-ids. The chosen IDs are written to a JSON file so the
whole team evaluates every policy on the same tracks.
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.baselines import first_crop, majority_vote  # noqa: E402
from yoro.dataset import list_video_ids, load_icdar_tracks  # noqa: E402
from yoro.evaluation import evaluate  # noqa: E402
from yoro.recognition import MODEL_NAME, load_model, recognize_crop  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", type=Path, default=Path("data/icdar2015-video"))
    parser.add_argument("--split", default="train")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--held-out", type=int, default=5, help="number of held-out videos")
    group.add_argument("--held-out-ids", nargs="+", help="explicit held-out video IDs")
    parser.add_argument("--split-file", type=Path, default=Path("results/held_out_videos.json"))
    args = parser.parse_args()

    # Pick held-out IDs from manifest.json first, then decode only those videos.
    videos = list_video_ids(args.dataset_root, args.split)
    held_out = (
        sorted(v.lower() for v in args.held_out_ids)
        if args.held_out_ids
        else videos[-args.held_out :]
    )
    unknown = set(held_out) - set(videos)
    if unknown:
        parser.error(f"Unknown video IDs: {sorted(unknown)}")
    train_ids = [v for v in videos if v not in held_out]

    test, test_refs = load_icdar_tracks(args.dataset_root, args.split, video_ids=held_out)
    crops = sum(len(t.crops) for t in test)
    print(f"{args.split}: {len(videos)} videos")
    print(f"Held-out: {len(held_out)} videos, {len(test)} tracks, {crops} crops")
    print(f"OCR model: {MODEL_NAME}")

    args.split_file.parent.mkdir(parents=True, exist_ok=True)
    args.split_file.write_text(
        json.dumps(
            {
                "split": args.split,
                "held_out_video_ids": held_out,
                "train_video_ids": train_ids,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved the video split to {args.split_file}")

    load_model()  # load weights before timing the policies

    for name, policy in (("First crop", first_crop), ("Majority vote", majority_vote)):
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
