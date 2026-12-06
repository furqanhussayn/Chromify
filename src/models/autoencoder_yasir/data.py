"""Read an identity-disjoint split and preprocess original CelebA portraits."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import IDENTITY_ANNOTATIONS_PATH, RAW_DATA_DIR, SPLITS_DIR, SUPPORTED_IMAGE_EXTENSIONS, TARGET_IMAGE_SIZE
from src.preprocessing.image_utils import crop_to_4_5, normalize_lab_channels, rgb_to_lab


SPLITS = ("train", "val", "test")


def read_identities(path: Path) -> dict[str, str]:
    identities = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            name, identity = line.split()
            if name in identities:
                raise ValueError(f"Duplicate identity annotation for {name}.")
            identities[name] = identity
    return identities


def load_splits(split_dir: Path, identities_path: Path):
    """Verify exact filenames and identity separation, and fingerprint split assignments."""
    split_files = {split: split_dir / f"{split}.txt" for split in SPLITS}
    missing = [path for path in (*split_files.values(), identities_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing split inputs: " + ", ".join(map(str, missing)))

    identities = read_identities(identities_path)

    splits, hashes, identity_splits = {}, {}, {}
    for split, path in split_files.items():
        contents = path.read_bytes()
        names = contents.decode("utf-8-sig").split()
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{path} must contain unique image names and cannot be empty.")
        for name in names:
            if "/" in name or "\\" in name or Path(name).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValueError(f"Expected a bare image filename in {path}: {name}")
            if name not in identities:
                raise ValueError(f"No identity annotation for {name}.")
            owner = identity_splits.setdefault(identities[name], split)
            if owner != split:
                raise ValueError(f"Identity overlap between {owner} and {split} at {name}.")
        splits[split] = names
        hashes[split] = sha256(contents).hexdigest()
    return splits, hashes


def index_images(source: Path, names: set[str]) -> dict[str, str]:
    """Map selected filenames to local files or members of a Kaggle ZIP."""
    if source.is_dir():
        candidates = (str(path) for path in source.rglob("*") if path.name in names and path.is_file())
        return _match_images(candidates, names)
    if source.is_file():
        with ZipFile(source) as archive:
            return _match_images(archive.namelist(), names)
    raise FileNotFoundError(f"CelebA source not found: {source}")


def _match_images(candidates, names: set[str]) -> dict[str, str]:
    images = {}
    for candidate in candidates:
        name = Path(candidate).name
        if name in names:
            if name in images:
                raise ValueError(f"Multiple source images match {name}.")
            images[name] = candidate
    missing = names - images.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} selected images are missing, including {min(missing)}.")
    return images


class PortraitDataset(Dataset):
    def __init__(self, source: Path, images: dict[str, str], names: list[str], include_rgb=False):
        self.archive_path = source if source.is_file() else None
        self.archive = None
        self.paths = [images[name] for name in names]
        self.include_rgb = include_rgb

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        if self.archive_path is not None and self.archive is None:
            self.archive = ZipFile(self.archive_path)
        stream = self.archive.open(path) if self.archive else open(path, "rb")
        with stream, Image.open(stream) as image:
            rgb = np.asarray(image.convert("RGB"))
        rgb = crop_to_4_5(rgb, *TARGET_IMAGE_SIZE)
        lab = normalize_lab_channels(rgb_to_lab(rgb))
        lightness, chroma = torch.from_numpy(lab.transpose(2, 0, 1).copy()).split([1, 2])
        if self.include_rgb:
            return lightness, chroma, rgb.copy()
        return lightness, chroma


def add_data_arguments(parser):
    parser.add_argument("--images", type=Path, default=RAW_DATA_DIR, help="Image directory or CelebA ZIP.")
    parser.add_argument("--splits", type=Path, default=SPLITS_DIR)
    parser.add_argument("--identities", type=Path, default=IDENTITY_ANNOTATIONS_PATH)
