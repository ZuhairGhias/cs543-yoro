"""Pretrained attention-based OCR from the PARSeq model hub.

Default model: TRBA (TPS-ResNet-BiLSTM-Attn), the closest public match to
YORO's ResNet + BLSTM + attention recognizer. Set ``YORO_OCR_MODEL=parseq``
to run the newer PARSeq model with the same interface.

The first call downloads code and weights through ``torch.hub``.
"""

from dataclasses import dataclass
from functools import lru_cache
import io
import math
import os
from collections.abc import Sequence

import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T

from .types import OCRResult, WordCrop

MODEL_NAME = os.environ.get("YORO_OCR_MODEL", "trba")
BATCH_SIZE = 64


@dataclass(frozen=True)
class OCRWithFeatures:
    result: OCRResult
    # One decoder hidden state per predicted character, shape (num_chars, 256).
    # These are the "character features" used for YORO's teacher targets
    # (section 3.3.1). Empty when the prediction is empty.
    char_features: np.ndarray


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=2)
def load_model(name: str = MODEL_NAME):
    # Optional: point YORO_PARSEQ_REPO at a local clone of baudm/parseq.
    local_repo = os.environ.get("YORO_PARSEQ_REPO")
    if local_repo:
        model = torch.hub.load(local_repo, name, source="local", pretrained=True)
    else:
        model = torch.hub.load("baudm/parseq", name, pretrained=True, trust_repo=True)
    return model.eval().to(_device())


@lru_cache(maxsize=2)
def _transform(img_size: tuple[int, int]) -> T.Compose:
    # Same preprocessing as the PARSeq hub demo.
    return T.Compose(
        [
            T.Resize(img_size, T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(0.5, 0.5),
        ]
    )


def _to_batch(crops: Sequence[WordCrop], model) -> torch.Tensor:
    transform = _transform(tuple(model.hparams.img_size))
    images = [Image.open(io.BytesIO(c.image)).convert("RGB") for c in crops]
    return torch.stack([transform(image) for image in images]).to(_device())


def _decode(model, logits: torch.Tensor) -> list[OCRResult]:
    labels, char_probs = model.tokenizer.decode(logits.softmax(-1))
    results = []
    for label, probs in zip(labels, char_probs):
        # Sequence confidence = product of per-token probabilities (incl. EOS).
        values = probs.tolist()
        confidence = float(math.prod(values)) if values else 0.0
        # Mean probability of the characters, without the end token (PCW).
        chars = values[: len(label)]
        char_mean = float(sum(chars) / len(chars)) if chars else None
        results.append(OCRResult(text=label, confidence=confidence, char_mean=char_mean))
    return results


@torch.inference_mode()
def recognize_crops(crops: Sequence[WordCrop], name: str = MODEL_NAME) -> list[OCRResult]:
    """Batched OCR for many crops."""
    model = load_model(name)
    results: list[OCRResult] = []
    for start in range(0, len(crops), BATCH_SIZE):
        batch = _to_batch(crops[start : start + BATCH_SIZE], model)
        results.extend(_decode(model, model(batch)))
    return results


def recognize_crop(crop: WordCrop) -> OCRResult:
    """The ``Recognizer`` used by the shared baselines and evaluation."""
    return recognize_crops([crop])[0]


@torch.inference_mode()
def recognize_with_features(crops: Sequence[WordCrop]) -> list[OCRWithFeatures]:
    """OCR plus per-character decoder features (TRBA only).

    In eval mode, TRBA's attention decoder calls ``generator`` once per
    decoding step with the LSTM hidden state that produces that step's
    character. A forward hook records those hidden states.
    """
    model = load_model("trba")
    generator = model.model.Prediction.generator
    outputs: list[OCRWithFeatures] = []

    for start in range(0, len(crops), BATCH_SIZE):
        steps: list[torch.Tensor] = []
        handle = generator.register_forward_hook(
            lambda _module, inputs, _output: steps.append(inputs[0].detach())
        )
        try:
            batch = _to_batch(crops[start : start + BATCH_SIZE], model)
            results = _decode(model, model(batch))
        finally:
            handle.remove()

        hidden = torch.stack(steps, dim=1).float().cpu().numpy()  # (B, steps, 256)
        for i, result in enumerate(results):
            features = hidden[i, : len(result.text)]
            outputs.append(OCRWithFeatures(result, features))
    return outputs
