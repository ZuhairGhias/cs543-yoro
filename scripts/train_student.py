"""Train an image-only crop scorer on the saved training videos."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yoro.dataset import load_icdar_tracks
from yoro.student import StudentScorer, crop_tensor, labeled_crops


def training_examples(dataset_root, labels_dir, split):
    if set(split["train_video_ids"]).intersection(split["held_out_video_ids"]):
        raise ValueError("Training and held-out videos overlap")

    examples = []
    for video_id in split["train_video_ids"]:
        path = labels_dir / f"{video_id}.jsonl"
        with path.open(encoding="utf-8") as source:
            labels = [json.loads(line) for line in source]
        if not labels:
            continue
        tracks, _ = load_icdar_tracks(dataset_root, split["split"], video_ids=[video_id])
        examples.extend(labeled_crops(tracks, labels))
    if not examples:
        raise ValueError("The training split contains no labeled crops")
    return examples


def collate_examples(examples):
    images = torch.stack([crop_tensor(crop) for crop, _ in examples])
    targets = torch.tensor([score for _, score in examples], dtype=torch.float32)
    return images, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/icdar2015-video"))
    parser.add_argument("--split-file", type=Path, default=Path("results/held_out_videos.json"))
    parser.add_argument("--labels-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/student.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss", choices=("l1", "mse"), default="l1",
                        help="l1 is YORO eq. 7 (mean absolute error); mse was the earlier default")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    examples = training_examples(args.dataset_root, args.labels_dir, split)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentScorer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                         collate_fn=collate_examples)
    loss_fn = torch.nn.functional.l1_loss if args.loss == "l1" else torch.nn.functional.mse_loss
    print(f"Training on {len(examples)} labeled crops using {device} ({args.loss} loss)")
    for epoch in range(args.epochs):
        total_error = 0.0
        for images, targets in batches:
            optimizer.zero_grad()
            predictions = model(images.to(device))
            loss = loss_fn(predictions, targets.to(device))
            loss.backward()
            optimizer.step()
            total_error += loss.item() * len(targets)
        print(f"Epoch {epoch + 1}: training {args.loss.upper()} {total_error / len(examples):.6f}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.checkpoint.parent) as directory:
        path = Path(directory) / "student.pt"
        torch.save({"weights": model.state_dict(), "split": split,
                    "training": {"examples": len(examples), "epochs": args.epochs,
                                 "batch_size": args.batch_size, "loss": args.loss,
                                 "seed": args.seed}}, path)
        path.replace(args.checkpoint)
    print(f"Saved {args.checkpoint}")


if __name__ == "__main__":
    main()
