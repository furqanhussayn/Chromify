"""Compare a selected U-Net checkpoint with baselines on validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from config import COLOR_DIR, GRAYSCALE_DIR, IMAGE_HEIGHT, IMAGE_WIDTH, SPLITS_DIR  # noqa: E402
from src.dataset import ColorizationDataset  # noqa: E402
from src.models.cnn_kazi.cnn import ColorizationCNN  # noqa: E402
from src.models.random_forest import RandomForestColorizer  # noqa: E402
from src.models.unet_furqan import ColorizationUNet, count_parameters  # noqa: E402
from src.preprocessing.image_utils import load_rgb_image  # noqa: E402
from src.training.unet_furqan.train_unet import (  # noqa: E402
    create_run_directory,
    get_git_revision,
    hash_source_files,
    read_split,
    write_json_atomic,
)
from src.utils.evaluation import (  # noqa: E402
    average_metrics,
    calculate_rgb_metrics,
    reconstruct_rgb_from_prediction,
)

RF_CHECKPOINT = ROOT / "checkpoints" / "random_forest_colorizer_5000_lab_l.pkl"
CNN_CHECKPOINT = ROOT / "checkpoints" / "cnn_colorizer_5000_lab_l.pt"
OUTPUT_ROOT = ROOT / "results" / "predictions" / "5000_lab_l" / "unet_furqan" / "validation"
BATCH_SIZE = 8
PANEL_SEED = 42
PANEL_COUNT = 12


class ChromaAccumulator:
    """Accumulate physical LAB chroma statistics with bounded memory."""

    def __init__(self) -> None:
        self.count = 0
        self.sum = np.zeros(2, dtype=np.float64)
        self.sum_squared = np.zeros(2, dtype=np.float64)
        self.chroma_sum = 0.0
        self.near_neutral_count = 0
        self.high_chroma_count = 0

    def add(self, ab: np.ndarray) -> None:
        values = np.asarray(ab, dtype=np.float64).reshape(-1, 2)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Chroma input must contain finite a/b pixels.")
        chroma = np.sqrt(np.square(values).sum(axis=1))
        self.count += len(values)
        self.sum += values.sum(axis=0)
        self.sum_squared += np.square(values).sum(axis=0)
        self.chroma_sum += float(chroma.sum())
        self.near_neutral_count += int(np.count_nonzero(chroma < 5.0))
        self.high_chroma_count += int(np.count_nonzero(chroma > 40.0))

    def as_dict(self) -> Dict[str, float]:
        if self.count == 0:
            raise ValueError("No chroma pixels were accumulated.")
        mean = self.sum / self.count
        std = np.sqrt(np.maximum(self.sum_squared / self.count - np.square(mean), 0.0))
        return {
            "a_std": float(std[0]),
            "b_std": float(std[1]),
            "mean_chroma": float(self.chroma_sum / self.count),
            "near_neutral_pct": float(100.0 * self.near_neutral_count / self.count),
            "high_chroma_over_40_pct": float(100.0 * self.high_chroma_count / self.count),
        }


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Selected U-Net checkpoint.")
    parser.add_argument("--run-name", help="Unique path-safe validation evaluation name.")
    parser.add_argument(
        "--max-images",
        type=int,
        help="Evaluate a deterministic subset of this many validation images.",
    )
    args = parser.parse_args(argv)
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive.")
    if args.run_name is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.run_name):
            parser.error("--run-name must be 1-64 path-safe ASCII letters, digits, '.', '_' or '-'.")
    return args


def select_validation_names(names: List[str], max_images: int | None) -> List[str]:
    """Select a deterministic, unique validation-only subset when requested."""
    if not names:
        raise ValueError("Validation split contains no image names.")
    if len(names) != len(set(names)):
        raise ValueError("Validation split contains duplicate image names.")
    if max_images is None:
        return names
    if max_images < 1 or max_images > len(names):
        raise ValueError(
            f"--max-images must be between 1 and the validation split size ({len(names)})."
        )
    return sorted(random.Random(PANEL_SEED).sample(names, max_images))


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint or split file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_models(
    checkpoint_path: Path,
) -> Tuple[ColorizationUNet, ColorizationCNN, RandomForestColorizer, Dict[str, object]]:
    """Load selected U-Net and fixed corrected baseline checkpoints safely."""
    device = torch.device("cpu")
    unet, unet_payload = load_unet_checkpoint(checkpoint_path, device)
    if not CNN_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Corrected CNN checkpoint not found: {CNN_CHECKPOINT}")
    cnn_payload = torch.load(CNN_CHECKPOINT, map_location=device, weights_only=True)
    if not isinstance(cnn_payload, dict) or "model_state_dict" not in cnn_payload:
        raise ValueError(f"Invalid CNN checkpoint structure: {CNN_CHECKPOINT}")
    cnn = ColorizationCNN()
    cnn.load_state_dict(cnn_payload["model_state_dict"], strict=True)
    cnn.eval()

    random_forest = RandomForestColorizer.load(RF_CHECKPOINT)
    return unet, cnn, random_forest, unet_payload


def load_unet_checkpoint(
    checkpoint_path: Path,
    device: torch.device | None = None,
) -> Tuple[ColorizationUNet, Dict[str, object]]:
    """Load a U-Net checkpoint safely and construct its recorded architecture."""
    device = device or torch.device("cpu")
    checkpoint_path = checkpoint_path.resolve()
    unet_payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(unet_payload, dict) or "model_state_dict" not in unet_payload:
        raise ValueError(f"Invalid U-Net checkpoint structure: {checkpoint_path}")
    model_config = unet_payload.get("model_config", {})
    if not isinstance(model_config, dict):
        raise ValueError(f"Invalid U-Net model configuration in checkpoint: {checkpoint_path}")
    base_channels = model_config.get("base_channels", 16)
    if not isinstance(base_channels, int) or base_channels < 1:
        raise ValueError(f"Invalid U-Net base channel count in checkpoint: {checkpoint_path}")
    unet = ColorizationUNet(base_channels=base_channels).to(device)
    unet.load_state_dict(unet_payload["model_state_dict"], strict=True)
    unet.eval()
    return unet, unet_payload


def save_comparison_sheet(
    names: List[str],
    predictions: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Save identical validation examples for each model in a five-column panel."""
    width, height = 160, 200
    label_height = 24
    row_height = height + label_height
    sheet = Image.new("RGB", (width * 5, row_height * len(names)), "white")
    draw = ImageDraw.Draw(sheet)
    titles = ("Original", "Grayscale", "Random Forest", "CNN", "U-Net")
    for row, name in enumerate(names):
        original = Image.open(COLOR_DIR / name).convert("RGB").resize(
            (width, height), Image.Resampling.LANCZOS
        )
        grayscale = Image.open(GRAYSCALE_DIR / name).convert("L").resize(
            (width, height), Image.Resampling.LANCZOS
        ).convert("RGB")
        images = (
            original,
            grayscale,
            Image.fromarray(predictions["random_forest"][name]).resize(
                (width, height), Image.Resampling.LANCZOS
            ),
            Image.fromarray(predictions["cnn"][name]).resize(
                (width, height), Image.Resampling.LANCZOS
            ),
            Image.fromarray(predictions["unet"][name]).resize(
                (width, height), Image.Resampling.LANCZOS
            ),
        )
        for column, image in enumerate(images):
            sheet.paste(image, (column * width, row * row_height))
            draw.text((column * width + 4, row * row_height + height + 3), name, fill="black")
    for column, title in enumerate(titles):
        draw.text((column * width + 4, 3), title, fill="black")
    sheet.save(output_path)


def evaluate_validation(
    checkpoint_path: Path,
    run_name: str,
    run_dir: Path,
    max_images: int | None = None,
) -> Dict[str, object]:
    """Evaluate every model on the same persisted validation names."""
    names = select_validation_names(read_split("val"), max_images)
    unet, cnn, random_forest, checkpoint_payload = load_models(checkpoint_path)
    selected_names = sorted(random.Random(PANEL_SEED).sample(names, min(PANEL_COUNT, len(names))))
    selected_set = set(selected_names)
    panel_predictions: Dict[str, Dict[str, np.ndarray]] = {
        model_name: {} for model_name in ("random_forest", "cnn", "unet")
    }
    image_metrics: Dict[str, List[Dict[str, float]]] = {
        model_name: [] for model_name in ("random_forest", "cnn", "unet")
    }
    chroma = {
        model_name: ChromaAccumulator()
        for model_name in ("ground_truth", "random_forest", "cnn", "unet")
    }
    loader = DataLoader(
        ColorizationDataset(image_names=names),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    offset = 0
    with torch.inference_mode():
        for inputs, targets in tqdm(loader, desc="Evaluating validation", unit="batch"):
            cnn_ab_batch = cnn(inputs).cpu().numpy()
            unet_ab_batch = unet(inputs).cpu().numpy()
            if tuple(inputs.shape[2:]) != (IMAGE_HEIGHT, IMAGE_WIDTH):
                raise ValueError(
                    f"Unexpected validation input dimensions: {tuple(inputs.shape[2:])}."
                )
            if not np.isfinite(targets.numpy()).all():
                raise FloatingPointError("Validation targets contain non-finite values.")
            grayscale_batch = np.rint(inputs[:, 0].numpy() * 255.0).astype(np.uint8)
            target_ab_batch = targets.numpy().transpose(0, 2, 3, 1) * 110.0
            if not np.isfinite(target_ab_batch).all():
                raise FloatingPointError("Validation LAB targets contain non-finite values.")
            for batch_index, grayscale in enumerate(grayscale_batch):
                name = names[offset + batch_index]
                target_rgb = load_rgb_image(COLOR_DIR / name)
                cnn_ab = cnn_ab_batch[batch_index].transpose(1, 2, 0)
                unet_ab = unet_ab_batch[batch_index].transpose(1, 2, 0)
                rf_ab = random_forest.predict_image(grayscale)
                predictions = {
                    "random_forest": rf_ab,
                    "cnn": cnn_ab,
                    "unet": unet_ab,
                }
                expected_ab_shape = (IMAGE_HEIGHT, IMAGE_WIDTH, 2)
                for model_name, predicted_ab in predictions.items():
                    if predicted_ab.shape != expected_ab_shape:
                        raise ValueError(
                            f"{model_name} prediction for {name} has shape "
                            f"{predicted_ab.shape}; expected {expected_ab_shape}."
                        )
                    if not np.isfinite(predicted_ab).all():
                        raise FloatingPointError(
                            f"{model_name} prediction for {name} contains non-finite values."
                        )
                if target_rgb.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
                    raise ValueError(
                        f"RGB target for {name} has shape {target_rgb.shape}; "
                        f"expected {(IMAGE_HEIGHT, IMAGE_WIDTH, 3)}."
                    )
                chroma["ground_truth"].add(target_ab_batch[batch_index])
                for model_name, predicted_ab in predictions.items():
                    chroma[model_name].add(predicted_ab * 110.0)
                    predicted_rgb = reconstruct_rgb_from_prediction(grayscale, predicted_ab)
                    if predicted_rgb.shape != target_rgb.shape or not np.isfinite(predicted_rgb).all():
                        raise ValueError(
                            f"{model_name} RGB reconstruction for {name} has invalid "
                            f"shape or non-finite values."
                        )
                    metrics = calculate_rgb_metrics(predicted_rgb, target_rgb)
                    if not all(math.isfinite(value) for value in metrics.values()):
                        raise FloatingPointError(
                            f"{model_name} RGB metrics for {name} are non-finite: {metrics}."
                        )
                    image_metrics[model_name].append(metrics)
                    if name in selected_set:
                        panel_predictions[model_name][name] = predicted_rgb
            offset += len(grayscale_batch)

    if offset != len(names):
        raise RuntimeError(f"Evaluated {offset} images, expected {len(names)}.")
    for model_name in panel_predictions:
        if set(panel_predictions[model_name]) != selected_set:
            raise RuntimeError(f"Incomplete visual panel predictions for {model_name}.")
    save_comparison_sheet(
        selected_names,
        panel_predictions,
        run_dir / "validation_comparisons.png",
    )
    report: Dict[str, object] = {
        "run_name": run_name,
        "split": "validation",
        "image_count": len(names),
        "panel_seed": PANEL_SEED,
        "panel_names": selected_names,
        "evaluation_subset": {
            "max_images": max_images,
            "selection_seed": PANEL_SEED if max_images is not None else None,
            "image_names": names if max_images is not None else None,
        },
        "rgb_metrics": {
            model_name: average_metrics(metrics)
            for model_name, metrics in image_metrics.items()
        },
        "chroma_metrics": {
            model_name: accumulator.as_dict()
            for model_name, accumulator in chroma.items()
        },
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint_payload.get("epoch"),
        "checkpoint_validation_loss": checkpoint_payload.get("validation_loss"),
        "unet_parameter_count": count_parameters(unet),
    }
    return report


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Selected U-Net checkpoint not found: {checkpoint_path}")
    for required_path in (CNN_CHECKPOINT, RF_CHECKPOINT, SPLITS_DIR / "val.txt"):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required validation evaluation input not found: {required_path}")
    if args.max_images is not None:
        select_validation_names(read_split("val"), args.max_images)
    run_name, run_dir = create_run_directory(args.run_name, OUTPUT_ROOT)
    report = evaluate_validation(checkpoint_path, run_name, run_dir, args.max_images)
    run_metadata = {
        "run_name": run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": get_git_revision(),
        "source_sha256": {
            **hash_source_files(),
            "src/training/unet_furqan/evaluate_unet.py": sha256_file(Path(__file__)),
        },
        "split": "validation",
        "validation_split_sha256": sha256_file(SPLITS_DIR / "val.txt"),
        "unet_checkpoint_sha256": sha256_file(checkpoint_path),
        "cnn_checkpoint_sha256": sha256_file(CNN_CHECKPOINT),
        "random_forest_checkpoint_sha256": sha256_file(RF_CHECKPOINT),
        "device": "cpu",
        "batch_size": BATCH_SIZE,
        "panel_seed": PANEL_SEED,
        "max_images": args.max_images,
    }
    write_json_atomic(run_dir / "run_metadata.json", run_metadata)
    write_json_atomic(run_dir / "validation_metrics.json", report)
    print(json.dumps(report, indent=2))
    print(f"Validation evaluation directory: {run_dir}")


if __name__ == "__main__":
    main()
