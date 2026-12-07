"""Predictor adapters for the existing CHROMIFY model implementations."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from src.models.autoencoder_yasir.model import ColorizationAutoencoder
from src.models.cnn_kazi.cnn import ColorizationCNN
from src.models.random_forest import RandomForestColorizer
from src.models.unet_furqan import ColorizationUNet


class Predictor(Protocol):
    def predict_ab(self, luminance: np.ndarray) -> np.ndarray:
        ...


class RandomForestPredictor:
    def __init__(self, model: RandomForestColorizer) -> None:
        self.model = model

    def predict_ab(self, luminance: np.ndarray) -> np.ndarray:
        return self.model.predict_image(luminance)


class TorchPredictor:
    def __init__(self, model: torch.nn.Module) -> None:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = model
        self.model.eval()

    def predict_ab(self, luminance: np.ndarray) -> np.ndarray:
        input_tensor = torch.from_numpy(
            luminance.astype(np.float32)[None, None, ...] / 255.0
        )
        with torch.inference_mode():
            predicted = self.model(input_tensor).detach().cpu()
        if predicted.shape != (1, 2, luminance.shape[0], luminance.shape[1]):
            raise RuntimeError(f"Unexpected model output shape: {tuple(predicted.shape)}")
        if not torch.isfinite(predicted).all():
            raise RuntimeError("The model produced non-finite chroma values.")
        return predicted[0].permute(1, 2, 0).numpy().astype(np.float32)


def load_random_forest(path: Path) -> Predictor:
    return RandomForestPredictor(RandomForestColorizer.load(path))


def load_cnn(path: Path) -> Predictor:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("Invalid CNN checkpoint structure.")
    model = ColorizationCNN()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return TorchPredictor(model)


def load_autoencoder(path: Path) -> Predictor:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_options"), dict):
        raise ValueError("Invalid autoencoder checkpoint configuration.")
    if not isinstance(payload.get("weights"), dict):
        raise ValueError("Invalid autoencoder checkpoint weights.")
    model = ColorizationAutoencoder(**payload["model_options"])
    model.load_state_dict(payload["weights"], strict=True)
    return TorchPredictor(model)


def load_unet(path: Path) -> Predictor:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("Invalid U-Net checkpoint structure.")
    model_config = payload.get("model_config", {})
    base_channels = model_config.get("base_channels", 16) if isinstance(model_config, dict) else 16
    if not isinstance(base_channels, int) or base_channels < 1:
        raise ValueError("Invalid U-Net base channel count.")
    model = ColorizationUNet(base_channels=base_channels)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return TorchPredictor(model)


def load_mobilenetv2(path: Path) -> Predictor:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Invalid MobileNetV2 checkpoint structure.")
    model_config = payload.get("model_config")
    if (
        not isinstance(model_config, dict)
        or model_config.get("architecture") != "mobilenet_v2_skip_decoder_v1"
    ):
        raise ValueError("Checkpoint architecture does not match MobileNetV2 colorizer.")
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Invalid MobileNetV2 checkpoint weights.")
    from src.models.mobilenetv2_huzaifa import MobileNetV2Colorizer

    model = MobileNetV2Colorizer()
    model.load_state_dict(state_dict, strict=True)
    return TorchPredictor(model)
