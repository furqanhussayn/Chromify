"""Local data checks and provenance; never create or modify a split."""

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import DataLoader

from config import IMAGE_HEIGHT, IMAGE_WIDTH
from src.dataset import ColorizationDataset, _load_identity_annotations


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def new_run(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
        raise ValueError("Run name must be 1-64 path-safe characters.")
    path = Path(root) / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_splits(data):
    """Validate persisted names, image and identity disjointness; read no pixels."""
    data = Path(data)
    splits, hashes = {}, {}
    for split in ("train", "val", "test"):
        path = data / "splits" / f"{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Obtain the team-approved split file: {path}. Do not regenerate splits.")
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Empty or duplicate names in {path}")
        if any('/' in n or '\\' in n or n in ('.', '..') for n in names):
            raise ValueError(f"Expected plain filenames in {path}")
        splits[split], hashes[split] = names, digest(path)
    identities = _load_identity_annotations(data / "annotations" / "identity_CelebA.txt")
    used_names, used_identities = set(), set()
    for split, names in splits.items():
        if used_names.intersection(names):
            raise ValueError("Image overlap between persisted splits.")
        missing = set(names) - identities.keys()
        if missing:
            raise ValueError(f"Missing identity annotations for {len(missing)} images in {split}.")
        groups = {identities[n] for n in names}
        if used_identities.intersection(groups):
            raise ValueError("Identity overlap between persisted splits.")
        used_names.update(names)
        used_identities.update(groups)
    return splits, hashes


def validate_images(data, names):
    """Reject missing, malformed, or obsolete luminance-grayscale preprocessing."""
    processed = Path(data) / "processed"
    for index, name in enumerate(names, 1):
        gray = cv2.imread(str(processed / "grayscale" / name), cv2.IMREAD_GRAYSCALE)
        lab = cv2.imread(str(processed / "lab" / name), cv2.IMREAD_COLOR)
        color = cv2.imread(str(processed / "color" / name), cv2.IMREAD_COLOR)
        if any(x is None for x in (gray, lab, color)):
            raise FileNotFoundError(f"Missing/unreadable processed color, grayscale or Lab image: {name}")
        if gray.shape != (IMAGE_HEIGHT, IMAGE_WIDTH) or lab.shape != (*gray.shape, 3) or color.shape != lab.shape:
            raise ValueError(f"Incorrect processed image dimensions: {name}")
        expected = cv2.cvtColor(color, cv2.COLOR_BGR2Lab)
        if not np.array_equal(gray, lab[..., 0]) or not np.array_equal(lab, expected):
            raise ValueError(f"Inconsistent Lab-L preprocessing: {name}. Use shared lossless preprocessing.")
        if index % 1000 == 0:
            print(f"Verified preprocessing: {index}/{len(names)}", flush=True)


def make_loader(data, names, batch_size, shuffle=False, horizontal_flip=False):
    processed = Path(data) / "processed"
    dataset = ColorizationDataset(processed / "grayscale", processed / "lab", names, horizontal_flip)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
