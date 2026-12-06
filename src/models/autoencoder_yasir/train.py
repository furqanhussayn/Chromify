"""Train the colorization autoencoder and optionally evaluate its best checkpoint."""

import argparse
import json
import logging
import math
import os
import platform
import random
import time
from dataclasses import asdict

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import CHECKPOINTS_DIR, RESULTS_DIR, TrainingConfig, add_run_argument
from .data import PortraitDataset, add_data_arguments, index_images, load_splits
from .model import ColorizationAutoencoder


def setup_runtime(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    return device


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for lightness, chroma in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(lightness.to(device)), chroma.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Encountered a non-finite chroma loss.")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * lightness.size(0)
    return total / len(loader.dataset)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def describe_hardware(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def train(args, settings):
    device = setup_runtime(settings.seed, settings.threads)
    splits, hashes = load_splits(args.splits, args.identities)
    images = index_images(args.images, set(splits["train"] + splits["val"]))
    run_dir = RESULTS_DIR / args.run
    checkpoint = CHECKPOINTS_DIR / args.run / "best.pt"
    if run_dir.exists() or checkpoint.parent.exists():
        raise FileExistsError(f"Run {args.run!r} already exists. Choose a new --run name.")
    run_dir.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "training.log", encoding="utf-8")],
    )

    train_data = PortraitDataset(args.images, images, splits["train"])
    val_data = PortraitDataset(args.images, images, splits["val"])
    train_loader = DataLoader(
        train_data, batch_size=settings.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(settings.seed),
    )
    val_loader = DataLoader(val_data, batch_size=settings.batch_size)
    model_options = {"base_channels": settings.base_channels, "latent_channels": settings.latent_channels}
    model = ColorizationAutoencoder(**model_options).to(device, memory_format=torch.channels_last)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    hardware = describe_hardware(device)
    summary = {
        "config": asdict(settings), "device": str(device), "hardware": hardware,
        "image_source": args.images.name,
        "torch_version": str(torch.__version__), "split_sha256": hashes,
        "split_sizes": {key: len(names) for key, names in splits.items()},
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "history": [], "completed": False,
    }
    logging.info("Training with %s on %s (%d train, %d validation)",
                 hardware, device, len(train_data), len(val_data))
    best_loss, best_epoch = math.inf, 0
    start = time.perf_counter()
    for epoch in range(1, settings.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save({
                "weights": model.state_dict(), "model_options": model_options,
                "epoch": epoch, "validation_loss": val_loss, "split_sha256": hashes,
            }, temp)
            temp.replace(checkpoint)
        summary["history"].append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
        summary.update(best_epoch=best_epoch, training_seconds=time.perf_counter() - start)
        write_json(run_dir / "training.json", summary)
        logging.info("Epoch %02d | train %.6f | val %.6f | LR %.3g", epoch, train_loss, val_loss, lr)
        if epoch - best_epoch >= settings.patience:
            logging.info("Early stopping after epoch %d", epoch)
            break
    summary["completed"] = True
    write_json(run_dir / "training.json", summary)
    logging.info("Best checkpoint at epoch %d (%.6f): %s", best_epoch, best_loss, checkpoint)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_run_argument(parser)
    parser.add_argument("--evaluate", action="store_true", help="Score validation and test after training.")
    defaults = asdict(TrainingConfig())
    for name, default in defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), default=default, type=type(default))
    args = parser.parse_args()
    settings = TrainingConfig(**{name: getattr(args, name) for name in defaults})
    if any(value <= 0 or not math.isfinite(value) for key, value in asdict(settings).items() if key != "seed"):
        parser.error("Epochs, batch size, learning rate, patience, channels and threads must be positive.")
    if not 0 <= settings.seed <= 2**32 - 1:
        parser.error("--seed must lie between 0 and 2^32 − 1.")
    try:
        train(args, settings)
        if args.evaluate:
            from .evaluate import evaluate

            evaluate(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
