"""Offline correctness checks. Synthetic fixtures are never benchmark results."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from src.models.mobilenetv2_huzaifa import MobileNetV2Colorizer
from src.preprocessing.image_utils import load_rgb_image
from src.utils.evaluation import calculate_rgb_metrics
from . import evaluate, train
from .common import digest, new_run, read_splits, validate_images


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        (self.data / "splits").mkdir(parents=True)
        (self.data / "annotations").mkdir()
        self.names = {"train": ["a.png", "b.png"], "val": ["c.png"], "test": ["d.png"]}
        for split, names in self.names.items():
            (self.data / "splits" / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        (self.data / "annotations/identity_CelebA.txt").write_text(
            "a.png 1\nb.png 1\nc.png 2\nd.png 3\n", encoding="utf-8")
        for folder in ("color", "lab", "grayscale"):
            (self.data / "processed" / folder).mkdir(parents=True)

    def image(self, name, seed=1):
        rgb = np.random.default_rng(seed).integers(20, 230, (160, 128, 3), dtype=np.uint8)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
        for folder, array in (("color", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                              ("lab", lab), ("grayscale", lab[..., 0])):
            self.assertTrue(cv2.imwrite(str(self.data / "processed" / folder / name), array))

    def test_portrait_backward_and_odd_shape(self):
        torch.manual_seed(42)
        model = MobileNetV2Colorizer()
        prediction = model(torch.rand(2, 1, 160, 128))
        self.assertEqual(tuple(prediction.shape), (2, 2, 160, 128))
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(model.encoder[0][0].weight.grad).all())
        self.assertGreater(model.encoder[0][0].weight.grad.abs().sum().item(), 0)
        model.eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.rand(1, 1, 161, 129)).shape), (1, 2, 161, 129))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 160, 128))

    def test_missing_splits_are_not_generated(self):
        path = self.data / "splits/test.txt"
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "team-approved"):
            read_splits(self.data)
        self.assertFalse(path.exists())

    def test_duplicate_and_image_overlap_rejected(self):
        path = self.data / "splits/val.txt"
        path.write_text("c.png\nc.png\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_splits(self.data)
        path.write_text("a.png\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Image overlap"):
            read_splits(self.data)

    def test_identity_overlap_rejected(self):
        (self.data / "annotations/identity_CelebA.txt").write_text(
            "a.png 1\nb.png 1\nc.png 1\nd.png 3\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Identity overlap"):
            read_splits(self.data)

    def test_preprocessing_consistency(self):
        self.image("a.png")
        validate_images(self.data, ["a.png"])
        cv2.imwrite(str(self.data / "processed/grayscale/a.png"), np.zeros((160, 128), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "Lab-L"):
            validate_images(self.data, ["a.png"])

    def test_chroma_physical_units(self):
        stats = evaluate.ChromaStats()
        stats.add(np.array([[0., 0.], [30 / 110, 40 / 110]]))
        result = stats.result()
        self.assertAlmostEqual(result["mean_chroma"], 25.)
        self.assertAlmostEqual(result["a_std"], 15.)
        self.assertAlmostEqual(result["b_std"], 20.)
        self.assertEqual(result["near_neutral_pct"], 50.)
        self.assertEqual(result["high_chroma_over_40_pct"], 50.)

    def test_runs_cannot_overwrite_or_escape(self):
        new_run(self.root, "unique")
        with self.assertRaises(FileExistsError):
            new_run(self.root, "unique")
        with self.assertRaises(ValueError):
            new_run(self.root, "../escape")

    def test_end_to_end_and_checkpoint_provenance(self):
        from src.utils.evaluation import structural_similarity
        self.assertIsNotNone(structural_similarity, "Install scikit-image for the integration test.")
        for i, name in enumerate(["a.png", "b.png", "c.png"]):
            self.image(name, i)
        _, hashes = read_splits(self.data)
        run = self.root / "training"
        run.mkdir()
        # There are deliberately no test pixels until AFTER training finishes.
        with patch.object(train, "new_run", return_value=run):
            train.main(["--data-dir", str(self.data), "--run-name", "synthetic", "--epochs", "1",
                        "--batch-size", "2", "--device", "cpu"])
        self.assertTrue((run / "best.pt").is_file())
        model, payload = evaluate.load_checkpoint(run / "best.pt", hashes, torch.device("cpu"))
        self.assertEqual(payload["epoch"], 1)
        with self.assertRaisesRegex(ValueError, "hashes differ"):
            evaluate.load_checkpoint(run / "best.pt", {**hashes, "test": "changed"}, torch.device("cpu"))
        self.image("d.png", 5)
        output = self.root / "evaluation"
        output.mkdir()
        with patch.object(evaluate, "new_run", return_value=output):
            evaluate.main(["--checkpoint", str(run / "best.pt"), "--data-dir", str(self.data),
                           "--run-name", "synthetic-eval", "--split", "test"])
        import json
        report = json.loads((output / "metrics.json").read_text())
        self.assertEqual(report["images"], 1)
        self.assertTrue((output / "comparison.png").is_file())
        # Independently compare reported numbers to the exact shared metric call.
        from PIL import Image
        with Image.open(output / "comparison.png") as sheet:
            self.assertEqual(sheet.size, (384, 182))
            rgb = np.asarray(sheet)[22:182, 256:384]
        expected = calculate_rgb_metrics(rgb, load_rgb_image(self.data / "processed/color/d.png"))
        for key, value in expected.items():
            self.assertAlmostEqual(report["rgb"][key], value)
        for split, expected_hash in hashes.items():
            self.assertEqual(digest(self.data / "splits" / f"{split}.txt"), expected_hash)
        # Re-loading a selected checkpoint must reproduce inference exactly.
        second, _ = evaluate.load_checkpoint(run / "best.pt", hashes, torch.device("cpu"))
        inputs = torch.rand(1, 1, 160, 128)
        with torch.no_grad():
            torch.testing.assert_close(model(inputs), second(inputs), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
