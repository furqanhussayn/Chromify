"""Focused tests for non-destructive U-Net run and augmentation infrastructure."""

from __future__ import annotations

import ast
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.dataset import ColorizationDataset
from src.models.unet_furqan import ColorizationUNet
from src.training.unet_furqan.evaluate_unet import (
    load_unet_checkpoint,
    select_validation_names,
)
from src.training.unet_furqan.train_unet import (
    create_run_directory,
    make_loader,
    parse_args,
    save_checkpoint_atomic,
)


class TinyDataset(Dataset):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int):
        if index != 0:
            raise IndexError(index)
        return torch.zeros(1, 16, 16), torch.zeros(2, 16, 16)


class UnetInfrastructureTests(unittest.TestCase):
    def test_synthetic_forward_backward_is_finite(self) -> None:
        model = ColorizationUNet(base_channels=2)
        inputs = torch.rand(1, 1, 16, 16)
        targets = torch.rand(1, 2, 16, 16)
        loss = nn.L1Loss()(model(inputs), targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_run_directory_refuses_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            name, run_dir = create_run_directory("run-once", root)
            self.assertEqual(name, "run-once")
            self.assertTrue(run_dir.is_dir())
            with self.assertRaises(FileExistsError):
                create_run_directory("run-once", root)

    def test_checkpoint_is_loadable_and_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "best_epoch_0001.pt"
            model = ColorizationUNet(base_channels=2)
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": {"base_channels": 2},
                "epoch": 1,
                "validation_loss": 0.25,
            }
            save_checkpoint_atomic(checkpoint, checkpoint_path)
            clone, restored = load_unet_checkpoint(checkpoint_path)
            self.assertEqual(restored["epoch"], 1)
            self.assertEqual(clone.encoder1.layers[0].out_channels, 2)
            original_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            with self.assertRaises(FileExistsError):
                save_checkpoint_atomic(checkpoint, checkpoint_path)
            self.assertEqual(
                hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                original_hash,
            )

    def test_horizontal_flip_is_disabled_by_default_and_paired(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            gray_dir = root / "gray"
            lab_dir = root / "lab"
            gray_dir.mkdir()
            lab_dir.mkdir()
            gray = np.arange(24, dtype=np.uint8).reshape(4, 6)
            lab = np.zeros((4, 6, 3), dtype=np.uint8)
            lab[..., 0] = gray
            lab[..., 1] = np.arange(24, dtype=np.uint8).reshape(4, 6)
            lab[..., 2] = 128
            self.assertTrue(cv2.imwrite(str(gray_dir / "sample.png"), gray))
            self.assertTrue(cv2.imwrite(str(lab_dir / "sample.png"), lab))

            baseline = ColorizationDataset(gray_dir, lab_dir, ["sample.png"])
            self.assertFalse(baseline.horizontal_flip)
            baseline_input, baseline_target = baseline[0]

            augmented = ColorizationDataset(
                gray_dir,
                lab_dir,
                ["sample.png"],
                horizontal_flip=True,
            )
            with patch("src.dataset.torch.rand", return_value=torch.tensor([0.0])):
                flipped_input, flipped_target = augmented[0]
            self.assertTrue(torch.equal(flipped_input, torch.flip(baseline_input, dims=(2,))))
            self.assertTrue(torch.equal(flipped_target, torch.flip(baseline_target, dims=(2,))))

    def test_baseline_configuration_keeps_augmentation_disabled(self) -> None:
        args = parse_args([])
        self.assertEqual(args.base_channels, 16)
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.learning_rate, 0.001)
        self.assertEqual(args.optimizer, "adam")
        self.assertEqual(args.loss, "l1")
        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.patience, 5)
        self.assertFalse(args.horizontal_flip)

    def test_loader_enables_flip_only_for_requested_training_data(self) -> None:
        with patch(
            "src.training.unet_furqan.train_unet.ColorizationDataset",
            return_value=TinyDataset(),
        ) as dataset_factory:
            make_loader(
                ["synthetic.png"],
                training=False,
                batch_size=1,
                seed=42,
                horizontal_flip=True,
            )
            self.assertFalse(dataset_factory.call_args.kwargs["horizontal_flip"])
            make_loader(
                ["synthetic.png"],
                training=True,
                batch_size=1,
                seed=42,
                horizontal_flip=True,
            )
            self.assertTrue(dataset_factory.call_args.kwargs["horizontal_flip"])

    def test_training_split_reads_are_limited_to_train_and_validation(self) -> None:
        source_path = Path(__file__).with_name("train_unet.py")
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        train_function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "train"
        )
        split_reads = {
            call.args[0].value
            for call in ast.walk(train_function)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "read_split"
            and call.args
            and isinstance(call.args[0], ast.Constant)
        }
        self.assertEqual(split_reads, {"train", "val"})
        self.assertFalse(
            any(
                isinstance(node, ast.Name) and node.id in {"test_names", "test_loader"}
                for node in ast.walk(train_function)
            )
        )

    def test_validation_evaluator_reads_only_validation_names(self) -> None:
        source_path = Path(__file__).with_name("evaluate_unet.py")
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        split_reads = {
            call.args[0].value
            for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "read_split"
            and call.args
            and isinstance(call.args[0], ast.Constant)
        }
        self.assertEqual(split_reads, {"val"})

    def test_validation_subset_is_deterministic_and_bounded(self) -> None:
        names = [f"{index:06d}.jpg" for index in range(500)]
        selected = select_validation_names(names, 8)
        self.assertEqual(selected, select_validation_names(names, 8))
        self.assertEqual(len(selected), 8)
        self.assertEqual(selected, sorted(selected))
        with self.assertRaises(ValueError):
            select_validation_names(names, 501)


if __name__ == "__main__":
    unittest.main()
