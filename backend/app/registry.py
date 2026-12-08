"""Lazy model registry for CPU-only local inference."""

from __future__ import annotations

import gc
from importlib.util import find_spec
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

from backend.app.predictors import (
    Predictor,
    load_autoencoder,
    load_cnn,
    load_mobilenetv2,
    load_random_forest,
    load_unet,
)


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"


MODEL_SPECS = {
    "mobilenetv2-huzaifa": {
        "id": "mobilenetv2-huzaifa",
        "name": "MobileNetV2",
        "description": "ImageNet-pretrained portrait colorization with a skip-connected decoder; colors can be muted.",
        "family": "MobileNetV2",
        "status": "available",
        "experimental": False,
        "default": False,
        "checkpoint": CHECKPOINTS / "mobilenetv2_huzaifa" / "mobilenet-imagenet-20261206" / "best.pt",
        "loader": load_mobilenetv2,
    },
    "random-forest": {
        "id": "random-forest",
        "name": "Random Forest",
        "description": "Traditional machine learning with local grayscale neighborhoods.",
        "family": "Random Forest",
        "status": "available",
        "experimental": False,
        "default": False,
        "checkpoint": CHECKPOINTS / "random_forest_colorizer_5000_lab_l.pkl",
        "loader": load_random_forest,
    },
    "cnn": {
        "id": "cnn",
        "name": "CNN",
        "description": "A lightweight convolutional network for LAB chroma prediction.",
        "family": "Convolutional neural network",
        "status": "available",
        "experimental": False,
        "default": False,
        "checkpoint": CHECKPOINTS / "cnn_colorizer_5000_lab_l.pt",
        "loader": load_cnn,
    },
    "unet": {
        "id": "unet",
        "name": "U-Net",
        "description": "A skip-connected deep learning model with validation-verified baseline weights.",
        "family": "U-Net",
        "status": "available",
        "experimental": False,
        "default": True,
        "checkpoint": CHECKPOINTS / "unet_furqan" / "runs" / "unet-baseline-20261204" / "best_epoch_0010.pt",
        "loader": load_unet,
    },
    "weighted-unet": {
        "id": "weighted-unet",
        "name": "Weighted U-Net",
        "description": "Chroma-weighted experimental U-Net. Its validation performance was slightly worse than the baseline.",
        "family": "U-Net",
        "status": "experimental",
        "experimental": True,
        "default": False,
        "checkpoint": CHECKPOINTS / "unet_furqan" / "runs" / "unet-chroma-weighted-20261204" / "best_epoch_0014.pt",
        "loader": load_unet,
    },
    "autoencoder-yasir": {
        "id": "autoencoder-yasir",
        "name": "Autoencoder",
        "description": "Convolutional portrait colorization trained on 5,000 CelebA images.",
        "family": "Autoencoder",
        "status": "available",
        "experimental": True,
        "default": False,
        "checkpoint": ROOT / "src" / "models" / "autoencoder_yasir" / "weights" / "celeba-5000.pt",
        "loader": load_autoencoder,
    },
}


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_id: Optional[str] = None
        self._active_predictor: Optional[Predictor] = None
        self._load_errors: Dict[str, str] = {}

    def list_models(self) -> list[dict]:
        result = []
        for model_id, spec in MODEL_SPECS.items():
            checkpoint_exists = spec["checkpoint"].is_file()
            status = spec["status"]
            if not checkpoint_exists:
                status = "unavailable"
                reason = "Checkpoint not found."
            elif model_id == "mobilenetv2-huzaifa" and find_spec("torchvision") is None:
                status = "unavailable"
                reason = "Required dependency 'torchvision' is not installed."
            elif model_id in self._load_errors:
                status = "unavailable"
                reason = self._load_errors[model_id]
            else:
                reason = None
            item = {
                "id": model_id,
                "name": spec["name"],
                "description": spec["description"],
                "family": spec["family"],
                "status": status,
                "experimental": spec["experimental"],
                "default": spec["default"],
            }
            if reason:
                item["unavailable_reason"] = reason
            result.append(item)
        return result

    def get(self, model_id: str) -> Predictor:
        if model_id not in MODEL_SPECS:
            raise KeyError("Unknown model identifier.")

        with self._lock:
            spec = MODEL_SPECS[model_id]
            checkpoint = spec["checkpoint"]
            if not checkpoint.is_file():
                raise FileNotFoundError("The selected model checkpoint is unavailable.")
            if model_id in self._load_errors:
                raise RuntimeError(self._load_errors[model_id])
            if self._active_id == model_id and self._active_predictor is not None:
                return self._active_predictor

            if self._active_predictor is not None:
                self._active_predictor = None
                self._active_id = None
                gc.collect()

            try:
                loader: Callable = spec["loader"]
                predictor = loader(checkpoint)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {str(exc)}"
                self._load_errors[model_id] = reason
                raise RuntimeError(reason) from exc

            self._active_id = model_id
            self._active_predictor = predictor
            return predictor

    def unload(self) -> None:
        with self._lock:
            self._active_predictor = None
            self._active_id = None
            gc.collect()

    @property
    def active_model_id(self) -> Optional[str]:
        with self._lock:
            return self._active_id
