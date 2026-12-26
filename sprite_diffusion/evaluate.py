"""Reproduce the sampler and guidance sweeps. All metrics use raw model outputs."""

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

from sprite_diffusion.diffusion import CLASSES, dataset, split_fingerprint
from sprite_diffusion.paths import BASELINE
from sprite_diffusion.sample import generate, grid_png, load


def make_probe(classes):
    return nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 48, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(48, 48, 3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(48 * 16, 96),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(96, classes),
    )


def fit_probe(x, y, *, flips=True):
    # Separate supervised predictor. No held-out image is used to fit this model.
    torch.manual_seed(31415)
    clf = make_probe(y.shape[1])
    clf.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(clf.parameters(), lr=0.002)
    w = 1 / y.sum(0)
    for _ in range(22):
        for ids in torch.randperm(len(x)).split(64):
            z = x[ids]
            if flips:
                z = torch.where(torch.rand(len(z), 1, 1, 1) < 0.5, z.flip(2), z)
            z = (z + torch.randn_like(z) * 0.06).clamp(-1, 1)
            opt.zero_grad(set_to_none=True)
            out = clf(z.permute(0, 3, 1, 2))
            nn.functional.cross_entropy(out, y[ids].argmax(1), weight=w).backward()
            opt.step()
    return clf.eval()


@torch.inference_mode()
def stats(clf, groups, train):
    """Macro averages give each class equal weight even on imbalanced real data."""
    per_class = []
    spread = []
    nearest = []
    copies = []
    reference = (train.flatten(1) + 1) / 2
    known = {row.tobytes() for row in reference.mul(255).round().byte().numpy()}
    for i, x in enumerate(groups):
        probs = clf(x.permute(0, 3, 1, 2)).argmax(1)
        per_class.append(int((probs == i).sum()))
        flat = (x.flatten(1) + 1) / 2
        # Average pairwise pixel RMS distance, excluding self-pairs.
        scale = flat.size(1) ** 0.5
        spread.append((torch.pdist(flat) / scale).mean().item())
        dist = torch.cdist(flat, reference).amin(1)
        nearest.append((dist / scale).mean().item())
        # Test exact membership after rounding to the exported 8-bit grid.
        rendered = flat.mul(255).round().byte().numpy()
        copies.append(sum(row.tobytes() in known for row in rendered))
    counts = [len(x) for x in groups]
    return {
        "hits": per_class,
        "counts": counts,
        "macro": sum(a / b for a, b in zip(per_class, counts)) / 5,
        "diversity": statistics.mean(spread),
        "nearest_rms": statistics.mean(nearest),
        "nearest_by_class": nearest,
        "copies": copies,
    }


@torch.inference_mode()
def experiment(root, model, clf, x, y, vx, vy, n, started):
    out = {
        "split": "mirror",
        "train_sha256": split_fingerprint(x, y),
        "model_sha256": hashlib.sha256((root / "model.pt").read_bytes()).hexdigest(),
        "classes": CLASSES,
        "seed": 2026,
        "n": n,
        "timing_batch": 32,
        "rows": [],
        "schedule": model.schedule_name,
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "probe_seed": 31415,
    }
    ref = [vx[vy[:, i] == 1] for i in range(5)]
    out["real"] = stats(clf, ref, x)
    print("held-out:", out["real"], flush=True)
    z = torch.randn(n, 16, 16, 3, generator=torch.Generator().manual_seed(2026))
    cases = [
        ("ddpm", 100, 1.5),
        ("ddim", 100, 1.5),
        ("ddim", 20, 1.5),
        ("ddim", 10, 1.5),
        ("ddim", 5, 1.5),
    ]
    cases += [("ddim", 20, w) for w in (0.0, 1.0, 2.0, 3.0)]
    examples = {}
    for alg, k, w in cases:

        def draw(noise, c, seed=2027, k=k, w=w, alg=alg):
            return generate(model, noise, c.expand(len(noise), -1), k, w, alg, seed)

        groups = []
        for c in torch.eye(5):
            groups.append(
                torch.cat(
                    [draw(chunk, c, 2027 + i) for i, chunk in enumerate(z.split(32))]
                )
            )
        m = stats(clf, groups, x)
        if w == 1.5:
            draw(z[:32], torch.eye(5)[0])
            times = []
            for _ in range(5):
                tic = time.perf_counter()
                draw(z[:32], torch.eye(5)[0])
                times.append(1000 * (time.perf_counter() - tic))
            m["ms_batch"] = statistics.median(times)
            m["timings"] = times
        rec = dict(alg=alg, steps=k, cfg=w, **m)
        print(rec, flush=True)
        out["rows"].append(rec)
        examples[alg, k, w] = torch.stack([a[:8] for a in groups])
    grid_png(root / "classes.png", examples["ddim", 20, 1.5].flatten(0, 1), 8, 6, 4)
    comparison = torch.cat(
        [examples[a, k, w][:, [0, 1]].flatten(0, 1) for a, k, w in cases[:5]]
    )
    grid_png(root / "samplers.png", comparison, 10, 6, 4)
    scales = [0.0, 1.0, 1.5, 2.0, 3.0]
    grid_png(
        root / "guidance.png",
        torch.cat([examples["ddim", 20, w][:, [0, 1]].flatten(0, 1) for w in scales]),
        10,
        6,
        4,
    )
    blend = []
    out["mixture"] = []
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        ctx = torch.tensor([1 - weight, 0.0, 0.0, 0.0, weight])
        mixed = torch.cat(
            [generate(model, b, ctx.expand(len(b), -1), 20, 1.5) for b in z.split(32)]
        )
        blend.append(mixed[:8])
        pred = clf(mixed.permute(0, 3, 1, 2)).argmax(1)
        out["mixture"].append(
            {"weight": weight, "predictions": pred.bincount(minlength=5).tolist()}
        )
    grid_png(root / "mixture.png", torch.cat(blend), 8, 6, 4)
    out["wall_seconds"] = round(time.perf_counter() - started, 3)
    out["peak_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024),
        1,
    )
    (root / "evaluation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--run", default=BASELINE / "cosine")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--n", type=int, default=128)
    opts = p.parse_args()
    if opts.n < 32:
        p.error("Use at least 32 samples per class")
    started = time.perf_counter()
    torch.set_num_threads(opts.threads)
    (x, y), (vx, vy) = dataset(opts.data)
    root = Path(opts.run)
    record = json.loads((root / "train.json").read_text())
    model_sha = hashlib.sha256((root / "model.pt").read_bytes()).hexdigest()
    if (
        record["settings"].get("split") != "mirror"
        or record["settings"].get("train_sha256") != split_fingerprint(x, y)
        or record.get("model_sha256") != model_sha
    ):
        p.error(
            "Checkpoint or training split mismatch. Retrain on the mirror-disjoint split."
        )
    clf = fit_probe(x, y)
    net = load(root / "model.pt")
    experiment(root, net, clf, x, y, vx, vy, opts.n, started)
