"""Evaluate the best checkpoint on validation and held-out test portraits."""

import argparse
import json
import math
from html import escape

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.evaluation import average_metrics, calculate_rgb_metrics, reconstruct_rgb_from_prediction

from .config import CHECKPOINTS_DIR, RESULTS_DIR, add_run_argument
from .data import PortraitDataset, add_data_arguments, index_images, load_splits
from .model import ColorizationAutoencoder
from .train import setup_runtime, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@torch.inference_mode()
def score(model, dataset, batch_size, device, output):
    scores, examples = [], []
    # Sample across the persisted ordering without picking by prediction quality.
    sample_indices = set(np.linspace(0, len(dataset) - 1, num=min(6, len(dataset)), dtype=int))
    for lightness, target, rgb in DataLoader(dataset, batch_size=batch_size):
        predictions = model(lightness.to(device)).cpu().numpy()
        for light, actual, predicted, original in zip(lightness.numpy(), target.numpy(), predictions, rgb.numpy()):
            grayscale = np.rint(light[0] * 255).astype(np.uint8)
            result = reconstruct_rgb_from_prediction(grayscale, predicted.transpose(1, 2, 0))
            metrics = calculate_rgb_metrics(result, original)
            metrics["chroma_mae"] = float(np.abs(predicted - actual).mean())
            if len(scores) in sample_indices:
                examples.append((grayscale, result, original))
            scores.append(metrics)

    fig, axes = plt.subplots(len(examples), 3, figsize=(7, 2.5 * len(examples)), squeeze=False)
    for row, example in zip(axes, examples):
        for axis, image in zip(row, example):
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)
            axis.axis("off")
    for axis, title in zip(axes[0], ("Grayscale input", "Colorized output", "Original RGB")):
        axis.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=130)
    plt.close(fig)
    means = average_metrics(scores)
    if not math.isfinite(means["psnr"]):
        means["psnr"] = "inf"
    return {"images": len(dataset), **means}


def plot_losses(history, best_epoch, output):
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = [entry["epoch"] for entry in history]
    ax.plot(epochs, [entry["train_loss"] for entry in history], "o-", label="Training")
    ax.plot(epochs, [entry["val_loss"] for entry in history], "o-", label="Validation")
    ax.axvline(best_epoch, linestyle="--", color="gray", label="Best checkpoint")
    ax.set(xlabel="Epoch", ylabel="Normalized LAB chroma L1")
    ax.set_xticks(epochs)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def write_report(run_dir, summary, metrics):
    rows = []
    for split, values in metrics.items():
        cells = [values["images"], values["chroma_mae"], values["mse"], values["psnr"], values["ssim"], values["mae"]]
        formatted = "".join(f"<td>{value:.6g}</td>" if isinstance(value, float) else f"<td>{value}</td>" for value in cells)
        rows.append(f"<tr><th scope='row'>{split}</th>{formatted}</tr>")
    last = summary["history"][-1]
    hardware = escape(summary["hardware"])
    run_name = escape(run_dir.name)
    report = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chromify Autoencoder Results</title>
<style>
body {{ font: 1rem/1.5 system-ui,sans-serif; margin: 2rem auto; padding: 0 1rem; max-width: 65rem; color: #17233a }}
table {{ border-collapse: collapse }} th,td {{ padding: .45rem; border-bottom: 1px solid #ddd; text-align: left }}
img {{ display: block; max-width: 100%; height: auto }} .table {{ overflow-x: auto }}
</style>
<main><h1>Chromify Autoencoder Results</h1><p>Run {run_name}</p>
<p>{len(summary["history"])} epochs, batch size {summary["config"]["batch_size"]},
{summary["parameters"]:,} parameters. Training took {summary["training_seconds"]:.1f} seconds
on {hardware} ({summary["device"]}).</p>
<p>Final epoch chroma L1 was {last["train_loss"]:.6f} for training and {last["val_loss"]:.6f} for
validation. The table uses the checkpoint from epoch {summary["best_epoch"]}.</p>
<div class="table"><table><thead><tr><th scope="col">Split</th><th scope="col">Images</th>
<th scope="col">Chroma MAE</th><th scope="col">RGB MSE</th><th scope="col">PSNR (dB)</th>
<th scope="col">SSIM</th><th scope="col">RGB MAE</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Training and validation loss</h2><img src="loss.png" alt="Training and validation chroma loss by epoch">
<h2>Validation portraits</h2><img src="validation_examples.png" alt="Grayscale inputs, colorized validation portraits and originals" loading="lazy">
<h2>Test portraits</h2><img src="test_examples.png" alt="Grayscale inputs, colorized test portraits and originals" loading="lazy">
</main></html>
"""
    (run_dir / "index.html").write_text(report, encoding="utf-8")


def evaluate(args):
    run_dir = RESULTS_DIR / args.run
    summary = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    if not summary["completed"]:
        raise ValueError("Training must complete before scoring the held-out test split.")
    settings = summary["config"]
    device = setup_runtime(settings["seed"], settings["threads"])
    checkpoint = torch.load(CHECKPOINTS_DIR / args.run / "best.pt", map_location=device, weights_only=True)
    splits, hashes = load_splits(args.splits, args.identities)
    if hashes != summary["split_sha256"] or hashes != checkpoint["split_sha256"]:
        raise ValueError("Split files do not match the training run.")
    if checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Checkpoint epoch does not match the training run.")
    images = index_images(args.images, set(splits["val"] + splits["test"]))
    model = ColorizationAutoencoder(**checkpoint["model_options"]).to(device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    metrics = {}
    for split, label in (("val", "validation"), ("test", "test")):
        dataset = PortraitDataset(args.images, images, splits[split], include_rgb=True)
        metrics[label] = score(model, dataset, settings["batch_size"], device, run_dir / f"{label}_examples.png")
    plot_losses(summary["history"], summary["best_epoch"], run_dir / "loss.png")
    write_json(run_dir / "metrics.json", metrics)
    write_report(run_dir, summary, metrics)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_run_argument(parser)
    args = parser.parse_args()
    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
