"""Lightweight encoder-decoder U-Net for LAB chroma prediction.

The network uses three downsampling stages and three corresponding upsampling
stages. Skip connections preserve portrait details while the bottleneck adds
larger spatial context than the baseline CNN.
"""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    """Two convolution, normalization, and activation blocks."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the convolutional block."""
        return self.layers(inputs)


class DownBlock(nn.Module):
    """Downsample once, then apply a double convolution block."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(input_channels, output_channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply pooling and convolution."""
        return self.layers(inputs)


class UpBlock(nn.Module):
    """Upsample, align, concatenate a skip connection, and convolve."""

    def __init__(self, input_channels: int, skip_channels: int, output_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            input_channels,
            output_channels,
            kernel_size=2,
            stride=2,
        )
        self.convolution = DoubleConv(output_channels + skip_channels, output_channels)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Merge the decoder feature map with its encoder skip feature."""
        inputs = self.upsample(inputs)
        if inputs.shape[-2:] != skip.shape[-2:]:
            raise ValueError(
                "U-Net feature maps have incompatible spatial shapes: "
                f"{inputs.shape[-2:]} and {skip.shape[-2:]}."
            )
        return self.convolution(torch.cat((skip, inputs), dim=1))


class ColorizationUNet(nn.Module):
    """Three-stage U-Net mapping normalized L input to normalized a/b output."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive.")

        self.encoder1 = DoubleConv(1, base_channels)
        self.encoder2 = DownBlock(base_channels, base_channels * 2)
        self.encoder3 = DownBlock(base_channels * 2, base_channels * 4)
        self.bottleneck = DownBlock(base_channels * 4, base_channels * 8)
        self.decoder3 = UpBlock(base_channels * 8, base_channels * 4, base_channels * 4)
        self.decoder2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.decoder1 = UpBlock(base_channels * 2, base_channels, base_channels)
        self.output = nn.Conv2d(base_channels, 2, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predict normalized LAB a and b channels."""
        encoder1 = self.encoder1(inputs)
        encoder2 = self.encoder2(encoder1)
        encoder3 = self.encoder3(encoder2)
        bottleneck = self.bottleneck(encoder3)
        decoder3 = self.decoder3(bottleneck, encoder3)
        decoder2 = self.decoder2(decoder3, encoder2)
        decoder1 = self.decoder1(decoder2, encoder1)
        return self.output(decoder1)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable model parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
