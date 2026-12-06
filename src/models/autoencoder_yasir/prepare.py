"""Select 5,000 CelebA portraits using identity-disjoint sampling."""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from config import IDENTITY_ANNOTATIONS_PATH, RANDOM_SEED, SUPPORTED_IMAGE_EXTENSIONS

from .config import MODEL_DIR
from .data import SPLITS, read_identities


LOCAL_SPLITS = MODEL_DIR / "splits"


def prepare(source, annotations, destination, seed):
    identities = read_identities(annotations)
    if source.is_dir():
        candidates = (path.name for path in source.rglob("*") if path.is_file())
        available = set(candidates)
    else:
        with ZipFile(source) as archive:
            available = {member.rsplit("/", 1)[-1] for member in archive.namelist()}
    groups = defaultdict(list)
    for name in sorted(available):
        if name in identities and Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            groups[identities[name]].append(name)

    rng = random.Random(seed)
    identity_ids = sorted(groups)
    rng.shuffle(identity_ids)
    train_end = len(identity_ids) * 8 // 10
    val_end = len(identity_ids) * 9 // 10
    partitions = (identity_ids[:train_end], identity_ids[train_end:val_end], identity_ids[val_end:])
    splits = {}
    for split, group, size in zip(SPLITS, partitions, (4000, 500, 500)):
        pool = [name for identity in group for name in groups[identity]]
        if len(pool) < size:
            raise ValueError(f"The {split} identity partition contains {len(pool)} images, requires {size}.")
        splits[split] = sorted(rng.sample(pool, size))
        print(f"{split}: {size} images across {len({identities[name] for name in splits[split]})} identities")

    destination.mkdir(parents=True)
    for split, names in splits.items():
        (destination / f"{split}.txt").write_bytes(("\n".join(names) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="Full CelebA image directory or ZIP.")
    parser.add_argument("--identities", type=Path, default=IDENTITY_ANNOTATIONS_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    try:
        prepare(args.images, args.identities, LOCAL_SPLITS, args.seed)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
