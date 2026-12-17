import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.dataset import load_icdar_tracks
from yoro.recognition import recognize_with_features
from yoro.teacher import build_teacher_targets


def write_video_targets(tracks, references, output_path: Path) -> None:
    labeled_crops = skipped_crops = skipped_tracks = 0
    with TemporaryDirectory(dir=output_path.parent) as staging_dir:
        staged_path = Path(staging_dir) / output_path.name
        with staged_path.open("w", encoding="utf-8") as output:
            for track in tracks:
                reference = references[track.video_id, track.track_id]
                readings = [
                    (reading.result.text, reading.char_features)
                    for reading in recognize_with_features(track.crops)
                ]
                targets = build_teacher_targets(reference, readings)
                if all(target is None for target in targets):
                    skipped_tracks += 1

                for crop, target in zip(track.crops, targets, strict=True):
                    if target is None:
                        skipped_crops += 1
                        continue
                    row = {
                        "video_id": track.video_id,
                        "track_id": track.track_id,
                        "frame_index": crop.box.frame_index,
                        "teacher_score": target,
                    }
                    output.write(json.dumps(row) + "\n")
                    labeled_crops += 1
        staged_path.replace(output_path)

    print(
        f"{output_path}: {labeled_crops} labels, {skipped_crops} skipped crops, "
        f"{skipped_tracks}/{len(tracks)} tracks without targets",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Label crops from the saved training videos.")
    parser.add_argument("video_id", nargs="?", help="Label just this training video.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/icdar2015-video"))
    parser.add_argument("--split-file", type=Path, default=Path("results/held_out_videos.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.split_file.is_file():
        parser.error(f"Missing {args.split_file}. Run scripts/run_baselines.py first.")
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    video_ids = split["train_video_ids"]
    if args.video_id is not None:
        video_id = args.video_id.lower()
        if video_id not in video_ids:
            parser.error(f"{video_id} is not in the saved training split.")
        video_ids = [video_id]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for video_id in video_ids:
        tracks, references = load_icdar_tracks(
            args.dataset_root, split["split"], video_ids=[video_id]
        )
        if not tracks:
            parser.error(f"No usable tracks found for {video_id}.")
        write_video_targets(tracks, references, args.output_dir / f"{video_id}.jsonl")


if __name__ == "__main__":
    main()
