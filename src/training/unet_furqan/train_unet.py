"""Reproducibly train Furqan's U-Net using train and validation splits only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, AdamW, Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from config import COLOR_DIR, SPLITS_DIR  # noqa: E402
from src.dataset import ColorizationDataset  # noqa: E402
from src.models.unet_furqan import ColorizationUNet, count_parameters  # noqa: E402
from src.preprocessing.image_utils import load_rgb_image  # noqa: E402
from src.utils.evaluation import (  # noqa: E402
    average_metrics,
    calculate_rgb_metrics,
    reconstruct_rgb_from_prediction,
)

RUNS_DIR = ROOT / "checkpoints" / "unet_furqan" / "runs"
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_EPOCHS = 20
DEFAULT_PATIENCE = 5
DEFAULT_SEED = 42
DEFAULT_BASE_CHANNELS = 16
SPLIT_NAMES = ("train", "val", "test")
SOURCE_FILES = (
    Path("src/training/unet_furqan/train_unet.py"),
    Path("src/models/unet_furqan/unet.py"),
    Path("src/dataset.py"),
    Path("src/preprocessing/image_utils.py"),
)


class ChromaWeightedL1Loss(nn.Module):
    """L1 loss with a bounded, target-chroma-derived spatial weight."""

    def compute_weights(self, targets: torch.Tensor) -> torch.Tensor:
        """Return normalized weights shaped [B, 1, H, W] for normalized LAB targets."""
        if targets.ndim != 4 or targets.shape[1] != 2:
            raise ValueError(
                "Chroma-weighted L1 targets must have shape [batch, 2, height, width]."
            )
        if not targets.is_floating_point():
            raise TypeError("Chroma-weighted L1 targets must use a floating-point dtype.")

        physical_ab = targets * 110.0
        chroma = torch.linalg.vector_norm(physical_ab, ord=2, dim=1, keepdim=True)
        weights = 1.0 + 0.5 * torch.clamp(chroma / 40.0, max=1.0)
        return weights / weights.mean(dim=(0, 2, 3), keepdim=True)

    def forward(self, prediction: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if prediction.shape != targets.shape:
            raise ValueError(
                "Chroma-weighted L1 prediction and target shapes must match; "
                f"received {tuple(prediction.shape)} and {tuple(targets.shape)}."
            )
        if prediction.device != targets.device:
            raise ValueError("Chroma-weighted L1 predictions and targets must be on the same device.")
        if not prediction.is_floating_point():
            raise TypeError("Chroma-weighted L1 predictions must use a floating-point dtype.")

        weights = self.compute_weights(targets)
        return (weights * torch.abs(prediction - targets)).mean()


def make_criterion(loss_name: str) -> nn.Module:
    """Construct the selected per-pixel objective."""
    if loss_name == "l1":
        return nn.L1Loss()
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss()
    if loss_name == "chroma_weighted_l1":
        return ChromaWeightedL1Loss()
    raise ValueError(f"Unsupported loss: {loss_name}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse a reproducible run configuration; defaults preserve the baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", help="Unique path-safe run name; refuses existing names.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--base-channels", type=int, default=DEFAULT_BASE_CHANNELS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--loss",
        choices=("l1", "smooth_l1", "chroma_weighted_l1"),
        default="l1",
        help="chroma_weighted_l1 is experimental; plain l1 remains the default.",
    )
    parser.add_argument(
        "--horizontal-flip",
        action="store_true",
        help="Apply a random paired horizontal flip to training samples only.",
    )
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative.")
    if args.base_channels < 1:
        parser.error("--base-channels must be positive.")
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--batch-size, --epochs, and --patience must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative.")
    if args.run_name is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.run_name):
        parser.error("--run-name must be 1-64 path-safe ASCII letters, digits, '.', '_' or '-'.")
    return args


def set_random_seeds(seed: int) -> None:
    """Seed Python, NumPy, and Torch while retaining the CPU's fast defaults."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_split(split_name: str) -> List[str]:
    """Read train or validation names; never parse the test split here."""
    if split_name not in ("train", "val"):
        raise ValueError("Training may read only the 'train' and 'val' splits.")
    path = SPLITS_DIR / f"{split_name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"Split file is empty: {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"Split file contains duplicate image names: {path}")
    return names


def hash_split_files() -> Dict[str, str]:
    """Hash split files as metadata without parsing/loading test examples."""
    hashes: Dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        path = SPLITS_DIR / f"{split_name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Split file not found: {path}")
        hashes[split_name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def get_git_revision() -> str:
    """Return the exact repository revision or fail before training."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    if not revision:
        raise RuntimeError("Git returned an empty revision; refusing an untracked run.")
    return revision


def hash_source_files() -> Dict[str, str]:
    """Hash implementation files so dirty/untracked code is reproducible."""
    hashes: Dict[str, str] = {}
    for relative_path in SOURCE_FILES:
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Source file needed for provenance is missing: {path}")
        hashes[relative_path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def create_run_directory(
    run_name: Optional[str] = None,
    runs_dir: Path = RUNS_DIR,
) -> Tuple[str, Path]:
    """Create a new run directory and refuse any existing directory."""
    if run_name is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_name = f"unet-{timestamp}-{uuid.uuid4().hex[:8]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_name):
        raise ValueError("Run name must be 1-64 path-safe ASCII letters, digits, '.', '_' or '-'.")
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_name, run_dir


def write_json_atomic(path: Path, payload: object, *, replace_existing: bool = False) -> None:
    """Write JSON atomically; create-only unless updating run-local history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace_existing:
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def save_checkpoint_atomic(checkpoint: Dict[str, object], path: Path) -> None:
    """Publish a complete checkpoint atomically without replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        torch.save(checkpoint, temporary_path)
        with temporary_path.open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def make_loader(
    image_names: List[str],
    *,
    training: bool,
    batch_size: int,
    seed: int,
    horizontal_flip: bool = False,
) -> DataLoader:
    """Build a bounded-memory loader; augmentation is restricted to training."""
    dataset = ColorizationDataset(
        image_names=image_names,
        horizontal_flip=training and horizontal_flip,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=training,
        num_workers=0,
        pin_memory=False,
        generator=generator,
    )


def run_epoch(
    model: ColorizationUNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[Optimizer] = None,
    phase: str = "validation",
) -> float:
    """Run one epoch and fail explicitly on non-finite data, outputs, or loss."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (inputs, targets) in enumerate(loader):
            inputs = inputs.to(device)
            targets = targets.to(device)
            if not torch.isfinite(inputs).all().item() or not torch.isfinite(targets).all().item():
                raise FloatingPointError(f"{phase} data contains non-finite values in batch {batch_index}.")
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            if not torch.isfinite(predictions).all().item():
                raise FloatingPointError(f"{phase} model output is non-finite in batch {batch_index}.")
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"{phase} loss is non-finite in batch {batch_index}.")
            if training:
                loss.backward()
                optimizer.step()
            batch_size = inputs.shape[0]
            total_loss += loss.item() * batch_size
            total_items += batch_size
    if total_items == 0:
        raise ValueError(f"{phase} loader produced no examples.")
    epoch_loss = total_loss / total_items
    if not math.isfinite(epoch_loss):
        raise FloatingPointError(f"{phase} epoch loss is non-finite.")
    return epoch_loss


def evaluate_validation_rgb(
    model: ColorizationUNet,
    image_names: List[str],
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Calculate shared RGB metrics on validation only, without retaining images."""
    loader = make_loader(
        image_names,
        training=False,
        batch_size=batch_size,
        seed=seed,
    )
    model.eval()
    per_image_metrics = []
    offset = 0
    with torch.inference_mode():
        for inputs, _ in tqdm(loader, desc="Verifying best checkpoint on validation", unit="batch"):
            predictions = model(inputs.to(device)).cpu().numpy()
            if not np.isfinite(predictions).all():
                raise FloatingPointError("Validation predictions contain non-finite values.")
            grayscale_batch = np.rint(inputs[:, 0].numpy() * 255.0).astype(np.uint8)
            for batch_index, predicted_ab in enumerate(predictions):
                image_name = image_names[offset + batch_index]
                predicted_rgb = reconstruct_rgb_from_prediction(
                    grayscale_batch[batch_index],
                    predicted_ab.transpose(1, 2, 0),
                )
                target_rgb = load_rgb_image(COLOR_DIR / image_name)
                per_image_metrics.append(calculate_rgb_metrics(predicted_rgb, target_rgb))
            offset += predictions.shape[0]
    return average_metrics(per_image_metrics)


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, object]:
    """Load a tensor-only checkpoint through PyTorch's restricted unpickler."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid U-Net checkpoint structure: {path}")
    return checkpoint


def make_optimizer(args: argparse.Namespace, model: ColorizationUNet) -> Optimizer:
    if args.optimizer == "adam":
        return Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    return AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)


def build_metadata(
    run_name: str,
    args: argparse.Namespace,
    model: ColorizationUNet,
    split_hashes: Dict[str, str],
) -> Dict[str, object]:
    git_status = subprocess.run(
        ["git", "status", "--short", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "run_name": run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": get_git_revision(),
        "git_status_at_start": git_status,
        "split_sha256": split_hashes,
        "source_sha256": hash_source_files(),
        "device": "cpu",
        "torch_version": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "determinism": {
            "python_numpy_torch_seed": args.seed,
            "dataloader_workers": 0,
            "dataloader_shuffle_seed": args.seed,
            "deterministic_algorithms_forced": False,
        },
        "model": {
            "class": "ColorizationUNet",
            "base_channels": args.base_channels,
            "trainable_parameters": count_parameters(model),
            "input_shape_per_example": [1, 160, 128],
            "output_shape_per_example": [2, 160, 128],
        },
        "data": {
            "image_shape_height_width": [160, 128],
            "input_normalization": "OpenCV LAB L / 255",
            "target_normalization": "(a,b - 128) / 110",
            "train_image_count": len(read_split("train")),
            "validation_image_count": len(read_split("val")),
        },
        "training": {
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": args.optimizer,
            "weight_decay": args.weight_decay,
            "loss": args.loss,
            "maximum_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "horizontal_flip_augmentation": args.horizontal_flip,
            "split_usage": "train and validation only; test split is hashed but not parsed or loaded",
        },
    }


def train(args: argparse.Namespace) -> Path:
    """Train and validate one new run, then restore and verify its best checkpoint."""
    set_random_seeds(args.seed)
    cpu_threads = max(1, min(4, os.cpu_count() or 1))
    torch.set_num_threads(cpu_threads)
    train_names = read_split("train")
    val_names = read_split("val")
    split_hashes = hash_split_files()
    device = torch.device("cpu")
    model = ColorizationUNet(base_channels=args.base_channels).to(device)
    metadata_name = args.run_name or f"unet-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    metadata = build_metadata(metadata_name, args, model, split_hashes)
    run_name, run_dir = create_run_directory(metadata_name)
    write_json_atomic(run_dir / "run_metadata.json", metadata)

    optimizer = make_optimizer(args, model)
    criterion = make_criterion(args.loss)
    train_loader = make_loader(
        train_names,
        training=True,
        batch_size=args.batch_size,
        seed=args.seed,
        horizontal_flip=args.horizontal_flip,
    )
    val_loader = make_loader(
        val_names,
        training=False,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    history: Dict[str, object] = {
        "train_loss": [],
        "validation_loss": [],
        "epochs": [],
    }
    write_json_atomic(run_dir / "training_history.json", history)
    best_loss = float("inf")
    best_epoch = 0
    best_checkpoint_path: Optional[Path] = None
    epochs_without_improvement = 0
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, phase="training"
        )
        validation_loss = run_epoch(model, val_loader, criterion, device, phase="validation")
        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        write_json_atomic(run_dir / "training_history.json", history, replace_existing=True)
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train_loss={train_loss:.6f}, validation_loss={validation_loss:.6f}"
        )

        if validation_loss < best_loss:
            checkpoint_name = f"best_epoch_{epoch:04d}.pt"
            best_checkpoint_path = run_dir / checkpoint_name
            save_checkpoint_atomic(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "run_name": run_name,
                    "git_revision": metadata["git_revision"],
                    "model_config": metadata["model"],
                    "training_config": metadata["training"],
                },
                best_checkpoint_path,
            )
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break

    if best_checkpoint_path is None:
        raise RuntimeError("No finite validation checkpoint was produced; refusing to report success.")
    checkpoint = load_checkpoint(best_checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    restored_validation_loss = run_epoch(model, val_loader, criterion, device, phase="restored validation")
    if not math.isclose(restored_validation_loss, best_loss, rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError(
            "Restored checkpoint validation loss differs from the saved best: "
            f"{restored_validation_loss} vs {best_loss}."
        )
    validation_rgb_metrics = evaluate_validation_rgb(
        model, val_names, args.batch_size, args.seed, device
    )
    summary = {
        "status": "completed",
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "restored_validation_loss": restored_validation_loss,
        "restored_checkpoint": best_checkpoint_path.name,
        "validation_rgb_metrics": validation_rgb_metrics,
        "training_duration_seconds": time.perf_counter() - start_time,
        "epochs_completed": len(history["epochs"]),
    }
    write_json_atomic(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"Run directory: {run_dir}")
    return run_dir


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_dir = train(args)
    print(f"Training and validation complete: {run_dir}")


if __name__ == "__main__":
    main()
