"""Convolutional encoder-decoder for portrait colorization."""

import torch
from torch import nn


class ColorizationAutoencoder(nn.Module):
    """Encode Lightness and decode two normalized LAB chroma channels."""

    def __init__(self, base_channels: int = 8, latent_channels: int = 48):
        super().__init__()
        if min(base_channels, latent_channels) < 1:
            raise ValueError("Channel counts must be positive.")
        self.encoder = nn.Sequential(
            nn.Conv2d(1, base_channels, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, 2 * base_channels, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * base_channels, latent_channels, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 2 * base_channels, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(2 * base_channels, base_channels, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(base_channels, 2, 4, stride=2, padding=1),
        )

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        chroma = self.decoder(self.encoder(lightness))
        height, width = lightness.shape[-2:]
        return chroma[..., :height, :width]
