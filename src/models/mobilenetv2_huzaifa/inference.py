"""Offline checkpoint loading and single-portrait inference for Huzaifa's model."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import BASE_DIR, IMAGE_HEIGHT, IMAGE_WIDTH
from src.preprocessing.image_utils import crop_to_4_5, load_rgb_image, rgb_to_lab
from src.utils.evaluation import reconstruct_rgb_from_prediction
from .mobilenetv2 import MobileNetV2Colorizer


CHECKPOINT_PATH = (BASE_DIR / "checkpoints/mobilenetv2_huzaifa"
                   / "mobilenet-imagenet-20261206/best.pt")


def load_predictor(path: Path = CHECKPOINT_PATH):
    """Restore on CPU without downloading ImageNet weights or reading a dataset."""
    from backend.app.predictors import TorchPredictor

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("model_config", {}).get(
        "architecture"
    ) != "mobilenet_v2_skip_decoder_v1":
        raise ValueError("Invalid MobileNetV2 checkpoint architecture.")
    model = MobileNetV2Colorizer(pretrained=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return TorchPredictor(model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    args = parser.parse_args(argv)
    if args.output.resolve() == args.input.resolve():
        parser.error("Choose an output path different from the input portrait.")
    rgb = crop_to_4_5(load_rgb_image(args.input), IMAGE_WIDTH, IMAGE_HEIGHT)
    lightness = rgb_to_lab(rgb)[..., 0]
    predictor = load_predictor(args.checkpoint)
    predicted_ab = predictor.predict_ab(lightness)
    output = reconstruct_rgb_from_prediction(lightness, predicted_ab)
    if output.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) or not np.isfinite(output).all():
        raise RuntimeError("Invalid reconstructed RGB image.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(args.output, format="PNG")
    print(f"Saved {IMAGE_WIDTH}x{IMAGE_HEIGHT} colorized PNG: {args.output}")


if __name__ == "__main__":
    main()
