"""Inference for MMOCR's ICDAR 2015 ResNet-18 FPNC checkpoint.

Architecture: https://github.com/open-mmlab/mmocr/tree/main/configs/textdet/dbnet
Only the probability branch is needed during inference.
"""

import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.models._utils import IntermediateLayerGetter


CHECKSUM = "7c0e94f2f52e014fa423f489e059640e10f765f3c34f38b80454d7b850174cfb"


def prepare_image(frame):
    h, w = frame.shape[:2]
    scale = min(1333 / max(h, w), 736 / min(h, w))
    width, height = max(1, int(w * scale + .5)), max(1, int(h * scale + .5))
    rgb = cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2RGB)
    image = rgb.astype(np.float32)
    image -= np.array([123.675, 116.28, 103.53], np.float32)
    image /= np.array([58.395, 57.12, 57.375], np.float32)
    x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
    return F.pad(x, (0, -width % 32, 0, -height % 32)), (height, width)


class DBNet(nn.Module):
    def __init__(self, path):
        super().__init__()
        if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError("Expected the official 7c0e94f2 DBNet ResNet-18 checkpoint")
        # The verified MMOCR archive also contains pickled training metadata.
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        stages = {f"layer{i}": str(i) for i in range(1, 5)}
        self.backbone = IntermediateLayerGetter(resnet18(weights=None), stages)
        self.head = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 64, 2, stride=2), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 2, stride=2), nn.Sigmoid(),
        )
        for module, prefix in [(self.backbone, "backbone."), (self.head, "det_head.binarize.")]:
            module.load_state_dict({k.removeprefix(prefix): v for k, v in state.items()
                                    if k.startswith(prefix)})
        self.lateral = nn.ModuleList()
        self.smooth = nn.ModuleList()
        for i, channels in enumerate((64, 128, 256, 512)):
            projection = nn.Conv2d(channels, 256, 1, bias=False)
            projection.load_state_dict({"weight": state[f"neck.lateral_convs.{i}.conv.weight"]})
            self.lateral.append(projection)
            layer = nn.Conv2d(256, 64, 3, padding=1, bias=False)
            layer.load_state_dict({"weight": state[f"neck.smooth_convs.{i}.conv.weight"]})
            self.smooth.append(layer)

    def forward(self, images):
        features = self.backbone(images).values()
        maps = [layer(x) for layer, x in zip(self.lateral, features)]
        for i in range(len(maps) - 1, 0, -1):
            maps[i - 1] = maps[i - 1] + F.interpolate(maps[i], size=maps[i - 1].shape[-2:])
        size = maps[0].shape[-2:]
        levels = [F.interpolate(layer(x), size=size) for layer, x in zip(self.smooth, maps)]
        return self.head(torch.cat(levels, dim=1)).squeeze(1)
