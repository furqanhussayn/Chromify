"""Default training configuration and local artifact paths."""

import re
from argparse import ArgumentTypeError
from dataclasses import dataclass
from pathlib import Path

from config import RANDOM_SEED


MODEL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = MODEL_DIR / "results"
CHECKPOINTS_DIR = MODEL_DIR / "checkpoints"


def add_run_argument(parser):
    def run_name(value):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
            raise ArgumentTypeError("Use 1–64 ASCII letters, digits, underscores or hyphens, starting with a letter or digit.")
        return value

    parser.add_argument("--run", required=True, type=run_name, help="Experiment run name.")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 12
    batch_size: int = 16
    learning_rate: float = 0.001
    patience: int = 5
    seed: int = RANDOM_SEED
    base_channels: int = 8
    latent_channels: int = 48
    threads: int = 4
