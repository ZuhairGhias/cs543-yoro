"""Image-only regression of OCR teacher quality scores."""

from collections.abc import Iterable, Iterator, Mapping
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from .types import TextTrack, WordCrop


def labeled_crops(
    tracks: Iterable[TextTrack], labels: Iterable[Mapping]
) -> Iterator[tuple[WordCrop, float]]:
    """Join sparse teacher labels to crops using their full source identity."""
    crops = {
        (track.video_id, track.track_id, crop.box.frame_index): crop
        for track in tracks
        for crop in track.crops
    }
    for row in labels:
        key = (row["video_id"], row["track_id"], row["frame_index"])
        yield crops[key], row["teacher_score"]


def crop_tensor(crop: WordCrop) -> torch.Tensor:
    with Image.open(BytesIO(crop.image)) as image:
        gray = image.convert("L").resize((100, 32), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(gray)).unsqueeze(0).float().div_(255)


class StudentScorer(nn.Module):
    """Small CNN producing one continuous teacher-score estimate per crop."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(32 * 2 * 4, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images).squeeze(1)

    @torch.inference_mode()
    def score(self, crop: WordCrop) -> float:
        device = next(self.parameters()).device
        return self(crop_tensor(crop).unsqueeze(0).to(device)).item()


def load_student(path: Path, device: torch.device) -> tuple[StudentScorer, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = StudentScorer().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["split"]
