"""Backend image preprocessing using CHROMIFY's shared LAB conventions."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from config import IMAGE_HEIGHT, IMAGE_WIDTH
from src.preprocessing.image_utils import (
    lab_l_channel,
    lab_to_rgb,
    resize_image,
    rgb_to_lab,
)


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def decode_uploaded_image(file_name: str, content: bytes) -> tuple[np.ndarray, dict[str, int]]:
    """Validate and decode an uploaded image without trusting its extension."""
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("The uploaded file exceeds the 10 MB limit.")

    suffix = Path(file_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Use JPG, JPEG, PNG, or WebP.")

    try:
        with Image.open(io.BytesIO(content)) as source:
            source.verify()
    except Exception as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    try:
        with Image.open(io.BytesIO(content)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Unsupported image format.")
            source.draft("RGB", None)
            image = ImageOps.exif_transpose(source).convert("RGB")
            width, height = image.size
            if width < 8 or height < 8:
                raise ValueError("The uploaded image is too small.")
            if width * height > MAX_PIXELS:
                raise ValueError("The uploaded image contains too many pixels.")
            rgb = np.asarray(image, dtype=np.uint8).copy()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not decode the uploaded image.") from exc

    return rgb, {"width": width, "height": height}


def prepare_cropped_image(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize RGB to 128 x 160 and derive the exact LAB-L model input."""
    rgb = resize_image(rgb, (IMAGE_WIDTH, IMAGE_HEIGHT))
    lab = rgb_to_lab(rgb)
    luminance = lab_l_channel(lab)
    if luminance.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise RuntimeError("Unexpected resized image dimensions.")
    return rgb, luminance, lab


def reconstruct_rgb(original_lab: np.ndarray, predicted_ab: np.ndarray) -> np.ndarray:
    """Combine original LAB-L with normalized predicted a/b channels."""
    if predicted_ab.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 2):
        raise ValueError(f"Unexpected chroma prediction shape: {predicted_ab.shape}")
    normalized_lab = np.empty((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.float32)
    normalized_lab[..., 0] = original_lab[..., 0].astype(np.float32) / 255.0
    normalized_lab[..., 1:3] = predicted_ab.astype(np.float32)
    return lab_to_rgb(normalized_lab)
