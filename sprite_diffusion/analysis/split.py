"""Audit RGB, horizontal flips and foreground masks across the two partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sprite_diffusion.diffusion import CLASSES, _load_unique, mirror_keys, split_indices


def describe(x, y):
    return {
        "images": len(x),
        "images_per_class": y.sum(0).astype(int).tolist(),
        "groups": len(set(mirror_keys(x))),
        "rgb_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "one_hot_sha256": hashlib.sha256(y.astype(np.uint8).tobytes()).hexdigest(),
    }


def overlap(a, b):
    """Count held-out rows that match at least one training row."""
    train = {row.tobytes() for row in a}
    masks = {row.tobytes() for row in a.min(-1) < 240}
    match = [row.tobytes() in train for row in b]
    flipped = [row[:, ::-1].tobytes() in train for row in b]
    shared = [
        m.tobytes() in masks or m[:, ::-1].tobytes() in masks for m in b.min(-1) < 240
    ]
    return {
        "rgb": sum(match),
        "flipped_rgb": sum(flipped),
        "mask_either_direction": sum(shared),
    }


def audit(directory):
    x, y = _load_unique(directory)
    # Reconstruct the previous pixel-only split strictly for the before/after audit.
    rng = np.random.default_rng(37)
    old_train, old_held = [], []
    for k in range(len(CLASSES)):
        order = rng.permutation(np.flatnonzero(y[:, k]))
        n = round(len(order) * 0.15)
        old_train.extend(order[n:])
        old_held.extend(order[:n])
    train, held = split_indices(x, y)
    report = {
        "classes": CLASSES,
        "split": "mirror",
        "seed": 37,
        "mask": "uint8 min(R,G,B) < 240, grouped up to horizontal reflection",
        "unique_rgb": len(x),
        "train_sha256": hashlib.sha256(
            x[train].tobytes() + y[train].astype(np.uint8).tobytes()
        ).hexdigest(),
        "unique_rgb_modulo_flip": len(
            {min(row.tobytes(), row[:, ::-1].tobytes()) for row in x}
        ),
        "train": describe(x[train], y[train]),
        "heldout": describe(x[held], y[held]),
        "before": overlap(x[old_train], x[old_held]),
        "after": overlap(x[train], x[held]),
    }
    if sorted(train + held) != list(range(len(x))) or any(report["after"].values()):
        raise ValueError("Lost rows or leakage in the split")
    if not np.array_equal(y[held].sum(0), y[old_held].sum(0)):
        raise ValueError("Class quotas changed")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    summary = json.dumps(audit(args.data), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(summary, encoding="utf-8")
    print(summary, end="")
