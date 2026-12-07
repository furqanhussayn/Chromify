"""Train only on train.txt; choose the best checkpoint using val.txt."""

import argparse
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn

from config import BASE_DIR, DATA_DIR, RANDOM_SEED
from src.models.mobilenetv2_huzaifa import MobileNetV2Colorizer, count_parameters
from .common import digest, make_loader, new_run, read_splits, validate_images, write_json


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch_index, (inputs, targets) in enumerate(loader, 1):
            inputs, targets = inputs.to(device), targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            loss = nn.functional.l1_loss(predictions, targets)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss; stopping without publishing a checkpoint.")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(inputs)
            count += len(inputs)
            if batch_index % 50 == 0:
                phase = "Training" if optimizer is not None else "Validation"
                print(f"{phase}: {batch_index}/{len(loader)} batches, mean L1={total/count:.6f}", flush=True)
    return total / count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=BASE_DIR / "checkpoints/mobilenetv2_huzaifa")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrained", action="store_true", help="Download ImageNet initialization (opt-in).")
    parser.add_argument("--horizontal-flip", action="store_true")
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Epochs, patience, batch size and learning rate must be positive.")
    splits, hashes = read_splits(args.data_dir)
    # The test pixels are never loaded during training or model selection.
    for split in ("train", "val"):
        validate_images(args.data_dir, splits[split])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    model = MobileNetV2Colorizer(pretrained=args.pretrained).to(device)
    run = new_run(args.output_root, args.run_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loaders = {s: make_loader(args.data_dir, splits[s], args.batch_size, s == "train",
                             args.horizontal_flip and s == "train") for s in ("train", "val")}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, capture_output=True, text=True)
    source_files = [Path(__file__), Path(__file__).with_name("common.py"),
                    BASE_DIR / "src/models/mobilenetv2_huzaifa/mobilenetv2.py",
                    BASE_DIR / "src/dataset.py", BASE_DIR / "src/preprocessing/image_utils.py",
                    BASE_DIR / "src/utils/evaluation.py", BASE_DIR / "config.py"]
    metadata = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "split_sha256": hashes, "split_counts": {s: len(n) for s, n in splits.items()},
                "identity_sha256": digest(args.data_dir / "annotations/identity_CelebA.txt"),
                "source_sha256": {str(p.relative_to(BASE_DIR)): digest(p) for p in source_files},
                "git_revision": revision.stdout.strip(), "torch": str(torch.__version__),
                "torchvision": str(torchvision.__version__), "parameters": count_parameters(model)}
    write_json(run / "metadata.json", metadata)
    best, stale, history = float("inf"), 0, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        train_loss = run_epoch(model, loaders["train"], device, optimizer)
        val_loss = run_epoch(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_l1": train_loss, "val_l1": val_loss})
        write_json(run / "history.json", history)
        print(history[-1], flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            # A unique run directory prevents overwriting another experiment.
            temporary = run / "best.tmp"
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch, "validation_loss": best, "metadata": metadata,
                        "model_config": {"architecture": "mobilenet_v2_skip_decoder_v1"}}, temporary)
            temporary.replace(run / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    restored = run_epoch(model, loaders["val"], device)
    write_json(run / "summary.json", {"best_epoch": checkpoint["epoch"], "validation_l1": restored,
                                       "epochs_completed": len(history), "seconds": time.perf_counter() - start,
                                       "checkpoint_sha256": digest(run / "best.pt")})
    print(f"Selected checkpoint: {run / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
