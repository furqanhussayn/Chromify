"""MobileNetV2 encoder with a skip-connected, full-resolution Lab decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class DecodeBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs), nn.ReLU(inplace=True),
        )


class MobileNetV2Colorizer(nn.Module):
    """Map Bx1xHxW L/255 to Bx2xHxW (a,b-128)/110.

    Pretraining is opt-in; construction and checkpoint loading work offline.
    Replicated L uses ImageNet channel normalization, without resizing/cropping
    the team's aligned portraits. The linear head preserves the Lab range.
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.encoder = mobilenet_v2(weights=weights).features
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.decoders = nn.ModuleList([
            DecodeBlock(1280 + 96, 128), DecodeBlock(128 + 32, 64),
            DecodeBlock(64 + 24, 32), DecodeBlock(32 + 16, 24),
        ])
        self.refine = DecodeBlock(24 + 1, 16)
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        if lightness.ndim != 4 or lightness.shape[1] != 1:
            raise ValueError("Expected input shape Bx1xHxW.")
        if min(lightness.shape[-2:]) < 32:
            raise ValueError("Input height and width must be at least 32.")
        x = (lightness.expand(-1, 3, -1, -1) - self.mean) / self.std
        skips = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in (1, 3, 6, 13):
                skips.append(x)
        for block, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        x = F.interpolate(x, size=lightness.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.refine(torch.cat((x, lightness), dim=1)))


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
