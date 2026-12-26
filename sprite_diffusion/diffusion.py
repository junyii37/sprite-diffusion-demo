"""Conditional 16 x 16 sprite diffusion. The model operates in NHWC layout."""

import hashlib
import math
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BASE = "https://raw.githubusercontent.com/Ryota-Kawamura/How-Diffusion-Models-Work/c8c795484de1715778375747a018b4032c5de0ba/"
FILES = {
    "sprites_1788_16x16.npy": "61cf3b7e3184f57f2bc2bf5e75fbcf08ba379241f58966c62a9716ef581b2916",
    "sprite_labels_nc_1788_16x16.npy": "b71222bd58b57cd99b1b92d830393e86ce215e0f69602f2c82aad1522f030ed7",
}
CLASSES = ["hero", "non-hero", "food", "spell", "side-facing"]
T = 100
SCHEDULES = ("cosine", "linear-variance")


def _load_unique(directory):
    """Verify both arrays and keep unique RGB images in lexicographic order."""
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    arrays = []
    for name, checksum in FILES.items():
        path = root / name
        if not path.exists():
            temp = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE + name, temp)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != checksum:
                raise ValueError("Invalid download: " + name)
            temp.replace(path)
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
            if digest.hexdigest() != checksum:
                raise ValueError("Checksum mismatch: " + name)
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    x, y = arrays
    assert x.shape == (89400, 16, 16, 3) and y.shape == (89400, 5)
    assert np.all(y.sum(1) == 1)
    assert all(
        np.array_equal(z[:1788], z[j : j + 1788])
        for z in arrays
        for j in range(1788, len(x), 1788)
    )
    _, keep, inv = np.unique(
        x[:1788].reshape(1788, -1), axis=0, return_index=True, return_inverse=True
    )
    assert np.array_equal(y[keep[inv.ravel()]], y[:1788])
    return x[keep], y[keep]


def mirror_keys(pixels):
    """A mask and its horizontal reflection share the same group key."""
    mask = pixels.min(axis=-1) < 240
    a = np.packbits(mask.reshape(len(mask), -1), axis=1)
    b = np.packbits(mask[:, :, ::-1].reshape(len(mask), -1), axis=1)
    return [min(u.tobytes(), v.tobytes()) for u, v in zip(a, b, strict=True)]


def split_indices(x, y):
    """Place whole groups on one side, preserving the original per-class quotas."""
    groups = {}
    labels = y.argmax(1)
    for i, key in enumerate(mirror_keys(x)):
        group = groups.setdefault(key, [])
        if group and labels[group[0]] != labels[i]:
            raise ValueError("Conflicting labels within a mirror group")
        group.append(i)
    rng = np.random.default_rng(37)
    train, heldout = [], []
    for k in range(len(CLASSES)):
        members = [g for _, g in sorted(groups.items()) if labels[g[0]] == k]
        sizes = np.array([len(g) for g in members])
        target = round(int(sizes.sum()) * 0.15)
        n_groups = round(len(members) * 0.15)
        # Sample 15% of groups, subject to the exact per-class image count.
        for _ in range(100_000):
            ids = rng.permutation(len(members))[:n_groups]
            if sizes[ids].sum() == target:
                break
        else:
            raise ValueError(f"No feasible group split found for {CLASSES[k]}")
        selected = set(ids.tolist())
        for j, group in enumerate(members):
            (heldout if j in selected else train).extend(group)
    return train, heldout


def dataset(directory):
    """Use only the mirror-disjoint split for both training and evaluation."""
    x, y = _load_unique(directory)
    train, heldout = split_indices(x, y)
    keys = mirror_keys(x)
    if {keys[i] for i in train}.intersection(keys[j] for j in heldout):
        raise ValueError("Foreground mask or its reflection crosses partitions")

    def unpack(indices):
        return torch.tensor(x[indices], dtype=torch.float32) / 127.5 - 1, torch.tensor(
            y[indices], dtype=torch.float32
        )

    return unpack(train), unpack(heldout)


def split_fingerprint(x, y):
    """Hash the ordered RGB bytes and labels, independently of torch serialization."""
    rgb = ((x + 1) * 127.5).round().byte().cpu().numpy()
    return hashlib.sha256(rgb.tobytes() + y.byte().cpu().numpy().tobytes()).hexdigest()


def fold(x):
    b, h, w, c = x.shape
    return (
        x.reshape(b, h // 2, 2, w // 2, 2, c)
        .transpose(2, 3)
        .reshape(b, h // 2, w // 2, c * 4)
    )


def unfold(x):
    b, h, w, c = x.shape
    return (
        x.reshape(b, h, w, 2, 2, c // 4)
        .transpose(2, 3)
        .reshape(b, 2 * h, 2 * w, c // 4)
    )


class Block(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.proj = nn.Linear(inp, out)
        self.cond = nn.Linear(96, out)
        self.post = nn.Sequential(nn.LayerNorm(out), nn.SiLU(), nn.Linear(out, out))

    def forward(self, x, c):
        u = self.proj(x) + self.cond(c)[:, None, None, :]
        return u + self.post(u)


class SpriteNet(nn.Module):
    """U-shaped patch network. At 1 x 1 every token sees the entire sprite."""

    def __init__(self, classes=5):
        super().__init__()
        self.schedule_name = "cosine"
        self.register_buffer("freq", torch.arange(1, 17).float() * math.pi)
        self.emb = nn.Sequential(
            nn.Linear(32 + classes, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU()
        )
        self.e1, self.e2, self.e3 = Block(12, 32), Block(128, 64), Block(256, 96)
        self.mid = Block(384, 256)
        self.d3, self.d2, self.d1 = Block(160, 128), Block(96, 96), Block(56, 48)
        self.out = nn.Linear(48, 12)

    def forward(self, x, t, y):
        z = t[:, None] * self.freq[None, :]
        c = self.emb(torch.cat([z.cos(), z.sin(), y], 1))
        a = self.e1(fold(x), c)
        b = self.e2(fold(a), c)
        d = self.e3(fold(b), c)
        h = self.mid(fold(d), c)
        for block, skip in [(self.d3, d), (self.d2, b), (self.d1, a)]:
            h = block(torch.cat([unfold(h), skip], -1), c)
        return unfold(self.out(h))


def schedule(t, kind="cosine"):
    """Signal and noise coefficients for normalized times in [0, 1]."""
    if kind == "cosine":
        a = (t * math.pi / 2).cos().clamp(0, 1)
        s = (t * math.pi / 2).sin()
    elif kind == "linear-variance":
        # Linear cumulative noise variance, not a linear per-step beta.
        a, s = (1 - t).sqrt(), t.sqrt()
    else:
        raise ValueError(f"Unknown noise schedule: {kind}")
    return a.reshape(-1, 1, 1, 1), s.reshape(-1, 1, 1, 1)


def loss(net, x, y, t, eps, kind="cosine"):
    a, s = schedule(t, kind)
    return F.mse_loss(net(a * x + s * eps, t, y), a * eps - s * x)
