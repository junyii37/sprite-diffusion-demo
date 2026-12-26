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


def dataset(directory):
    """Check input, remove identical images before splitting, stratify by class."""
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
    labels = y[keep].argmax(1)
    rng = np.random.default_rng(37)
    train, test = [], []
    for k in range(5):
        ids = rng.permutation(keep[labels == k])
        n = round(len(ids) * 0.15)
        train.extend(ids[n:])
        test.extend(ids[:n])

    def unpack(indices):
        return torch.tensor(x[indices], dtype=torch.float32) / 127.5 - 1, torch.tensor(
            y[indices], dtype=torch.float32
        )

    return unpack(train), unpack(test)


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

    def __init__(self):
        super().__init__()
        self.schedule_name = "cosine"
        self.register_buffer("freq", torch.arange(1, 17).float() * math.pi)
        self.emb = nn.Sequential(
            nn.Linear(37, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU()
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
