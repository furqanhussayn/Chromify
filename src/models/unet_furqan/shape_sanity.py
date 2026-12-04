"""Check U-Net shapes, finite values, device handling, and invalid dimensions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.models.unet_furqan import ColorizationUNet


def main() -> None:
    """Verify supported batches and fail clearly for non-divisible dimensions."""
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ColorizationUNet().to(device)
    model.eval()
    with torch.inference_mode():
        for batch_size in (1, 16):
            inputs = torch.zeros(batch_size, 1, 160, 128, device=device)
            outputs = model(inputs)
            expected_shape = (batch_size, 2, 160, 128)
            if tuple(outputs.shape) != expected_shape:
                raise AssertionError(f"Expected {expected_shape}, got {tuple(outputs.shape)}")
            if outputs.device != device:
                raise AssertionError(f"Expected output on {device}, got {outputs.device}")
            if not torch.isfinite(outputs).all().item():
                raise AssertionError(f"Model returned non-finite values for batch size {batch_size}.")
            print(f"Passed batch {batch_size} on {device}: {tuple(outputs.shape)}")

        try:
            model(torch.zeros(1, 1, 161, 128, device=device))
        except ValueError as exc:
            if "incompatible spatial shapes" not in str(exc):
                raise AssertionError(f"Invalid dimensions failed unclearly: {exc}") from exc
        else:
            raise AssertionError("Expected dimensions not divisible by 8 to fail clearly.")

    print(f"U-Net shape and safety checks passed on {device}.")


if __name__ == "__main__":
    main()
