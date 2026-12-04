"""Focused tests for the experimental chroma-weighted L1 objective."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from src.training.unet_furqan.train_unet import (
    ChromaWeightedL1Loss,
    make_criterion,
    parse_args,
)


class ChromaWeightedL1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.criterion = ChromaWeightedL1Loss()

    def test_chroma_weights_follow_formula_and_normalize_mean(self) -> None:
        targets = torch.zeros(1, 2, 1, 4)
        targets[0, 0, 0] = torch.tensor([0.0, 20.0, 40.0, 60.0]) / 110.0

        weights = self.criterion.compute_weights(targets)
        expected = torch.tensor([1.0, 1.25, 1.5, 1.5]) / 1.3125

        self.assertEqual(tuple(weights.shape), (1, 1, 1, 4))
        torch.testing.assert_close(weights[0, 0, 0], expected)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=7)

    def test_same_spatial_weight_is_applied_to_both_channels(self) -> None:
        targets = torch.zeros(1, 2, 1, 2)
        targets[0, 0, 0, 1] = 40.0 / 110.0
        prediction = (targets + 0.25).requires_grad_()

        self.criterion(prediction, targets).backward()

        gradients = prediction.grad.abs()
        torch.testing.assert_close(gradients[:, 0], gradients[:, 1])
        torch.testing.assert_close(
            gradients[0, 0, 0, 1] / gradients[0, 0, 0, 0],
            torch.tensor(1.5),
        )

    def test_loss_and_prediction_gradients_are_finite_and_nonzero(self) -> None:
        targets = torch.randn(2, 2, 4, 5) * 0.2
        prediction = torch.randn_like(targets, requires_grad=True)

        loss = self.criterion(prediction, targets)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(prediction.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all().item())
        self.assertGreater(float(prediction.grad.abs().sum()), 0.0)

    def test_shape_and_dtype_errors_are_clear(self) -> None:
        with self.assertRaisesRegex(ValueError, "shapes must match"):
            self.criterion(torch.zeros(1, 2, 2, 2), torch.zeros(1, 2, 2, 3))
        with self.assertRaisesRegex(ValueError, "shape \\[batch, 2, height, width\\]"):
            self.criterion.compute_weights(torch.zeros(1, 2, 2))
        with self.assertRaisesRegex(ValueError, "shape \\[batch, 2, height, width\\]"):
            self.criterion.compute_weights(torch.zeros(1, 1, 2, 2))
        with self.assertRaisesRegex(TypeError, "floating-point"):
            self.criterion.compute_weights(torch.zeros(1, 2, 2, 2, dtype=torch.int64))

    def test_loss_is_deterministic(self) -> None:
        targets = torch.randn(2, 2, 3, 4) * 0.15
        prediction = torch.randn_like(targets)

        first = self.criterion(prediction, targets)
        second = self.criterion(prediction, targets)

        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(
            self.criterion.compute_weights(targets),
            self.criterion.compute_weights(targets),
        ))

    def test_plain_l1_remains_the_default_and_unchanged(self) -> None:
        args = parse_args([])
        self.assertEqual(args.loss, "l1")
        self.assertIsInstance(make_criterion(args.loss), nn.L1Loss)

        prediction = torch.randn(2, 2, 3, 4)
        targets = torch.randn_like(prediction)
        actual = make_criterion("l1")(prediction, targets)
        expected = nn.L1Loss()(prediction, targets)
        self.assertTrue(torch.equal(actual, expected))

    def test_experimental_loss_is_an_explicit_cli_choice(self) -> None:
        args = parse_args(["--loss", "chroma_weighted_l1"])
        self.assertEqual(args.loss, "chroma_weighted_l1")
        self.assertIsInstance(make_criterion(args.loss), ChromaWeightedL1Loss)


if __name__ == "__main__":
    unittest.main()
