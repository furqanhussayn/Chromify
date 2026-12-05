"""Evaluate a frozen checkpoint on validation or the final shared test split."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from config import BASE_DIR, DATA_DIR
from src.models.mobilenetv2_huzaifa import MobileNetV2Colorizer
from src.preprocessing.image_utils import load_rgb_image
from src.utils.evaluation import average_metrics, calculate_rgb_metrics, reconstruct_rgb_from_prediction
from .common import digest, make_loader, new_run, read_splits, validate_images, write_json


class ChromaStats:
    """Bounded-memory physical Lab statistics, with population deviations."""

    def __init__(self):
        self.count = 0
        self.sums = np.zeros(2, dtype=np.float64)
        self.squares = np.zeros(2, dtype=np.float64)
        self.chroma_sum = 0.
        self.neutral = self.high = 0

    def add(self, normalized_ab):
        values = np.asarray(normalized_ab, dtype=np.float64).reshape(-1, 2) * 110.
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Chroma must contain finite a/b pixels.")
        chroma = np.linalg.norm(values, axis=1)
        self.count += len(values)
        self.sums += values.sum(axis=0)
        self.squares += np.square(values).sum(axis=0)
        self.chroma_sum += chroma.sum()
        self.neutral += int((chroma < 5).sum())
        self.high += int((chroma > 40).sum())

    def result(self):
        if not self.count:
            raise ValueError("No chroma pixels.")
        means = self.sums / self.count
        std = np.sqrt(np.maximum(0, self.squares / self.count - means ** 2))
        return {"a_mean": float(means[0]), "b_mean": float(means[1]),
                "a_std": float(std[0]), "b_std": float(std[1]),
                "mean_chroma": float(self.chroma_sum / self.count),
                "near_neutral_pct": 100. * self.neutral / self.count,
                "high_chroma_over_40_pct": 100. * self.high / self.count}


def load_checkpoint(path, hashes, device):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("model_config", {}).get("architecture") != "mobilenet_v2_skip_decoder_v1":
        raise ValueError("Checkpoint architecture does not match MobileNetV2 colorizer.")
    if payload.get("metadata", {}).get("split_sha256") != hashes:
        raise ValueError("Checkpoint and current shared split hashes differ.")
    model = MobileNetV2Colorizer().to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload


def evaluate(model, names, data, device, batch_size, output):
    """Use shared RGB reconstruction/metrics; retain only the first 8 panel rows."""
    loader = make_loader(data, names, batch_size)
    predicted_stats, target_stats = ChromaStats(), ChromaStats()
    per_image = []
    panel_count = min(8, len(names))
    width, height, header = 128, 160, 22
    sheet = Image.new("RGB", (width * 3, header + height * panel_count), "white")
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(("Original", "Lab L input", "MobileNetV2")):
        draw.text((width * column + 3, 4), title, fill="black")
    model.eval()
    offset = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            predictions = model(inputs.to(device)).cpu().numpy().transpose(0, 2, 3, 1)
            expected = (len(inputs), *inputs.shape[-2:], 2)
            if predictions.shape != expected or not np.isfinite(predictions).all():
                raise ValueError("Non-finite or incorrectly shaped a/b prediction.")
            predicted_stats.add(predictions)
            target_stats.add(targets.numpy().transpose(0, 2, 3, 1))
            for index, prediction in enumerate(predictions):
                position = offset + index
                name = names[position]
                gray = np.rint(inputs[index, 0].numpy() * 255.).astype(np.uint8)
                rgb = reconstruct_rgb_from_prediction(gray, prediction)
                target = load_rgb_image(Path(data) / "processed/color" / name)
                per_image.append({"image": name, **calculate_rgb_metrics(rgb, target)})
                if position < panel_count:
                    for column, array in enumerate((target, np.repeat(gray[..., None], 3, axis=2), rgb)):
                        sheet.paste(Image.fromarray(array), (width * column, header + height * position))
            offset += len(inputs)
    sheet.save(output / "comparison.png")
    write_json(output / "per_image_metrics.json", per_image)
    return {"images": len(names),
            "rgb": average_metrics([{k: v for k, v in row.items() if k != "image"} for row in per_image]),
            "chroma_prediction": predicted_stats.result(), "chroma_target": target_stats.result(),
            "panel_images": names[:panel_count]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=BASE_DIR / "results/mobilenetv2_huzaifa")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    # Require the same SSIM implementation as the team's published comparison.
    from src.utils.evaluation import structural_similarity
    if structural_similarity is None:
        raise RuntimeError("Install scikit-image before comparable evaluation; fallback SSIM differs.")
    splits, hashes = read_splits(args.data_dir)
    device = torch.device(args.device)
    model, payload = load_checkpoint(args.checkpoint, hashes, device)
    identity_hash = digest(args.data_dir / "annotations/identity_CelebA.txt")
    if payload["metadata"].get("identity_sha256") != identity_hash:
        raise ValueError("Identity annotation hash differs from training.")
    validate_images(args.data_dir, splits[args.split])
    output = new_run(args.output_root / args.split, args.run_name)
    report = evaluate(model, splits[args.split], args.data_dir, device, args.batch_size, output)
    report.update({"split": args.split, "split_sha256": hashes,
                   "checkpoint_sha256": digest(args.checkpoint), "best_epoch": payload["epoch"],
                   "ssim_implementation": "skimage.metrics.structural_similarity",
                   "chroma_units": "physical Lab; raw prediction before RGB gamut clipping",
                   "reference_rf_test_unverified_same_split": {"mae": .04289, "psnr": 24.946, "ssim": .92237}})
    write_json(output / "metrics.json", report)
    print(f"Metrics and comparison: {output}")


if __name__ == "__main__":
    main()
