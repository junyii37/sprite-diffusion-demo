"""Cross training schedules with five-step DDIM grids using frozen weights."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from sprite_diffusion.diffusion import CLASSES, T, dataset, split_fingerprint
from sprite_diffusion.evaluate import fit_probe, stats
from sprite_diffusion.paths import BASELINE
from sprite_diffusion.sample import generate, grid_png, load

MODELS = {name: BASELINE / name for name in ("cosine", "linear-variance")}
ORIGINAL = {"cosine": "angle", "linear-variance": "variance"}
STEPS, CFG, N = 5, 1.5, 128
# Report noise is separate from the four paired noise batches for training seed 201.
SEEDS = [2026, 20100, 20101, 20102, 20103]


def nodes(kind, spacing):
    """Invert the training noise map for each target and round to a trained index."""
    if kind not in MODELS:
        raise ValueError(kind)
    grid = []
    for k in range(STEPS, -1, -1):
        u = k / STEPS
        if spacing == "angle":
            t = u if kind == "cosine" else math.sin(math.pi * u / 2) ** 2
        elif spacing == "variance":
            t = 2 * math.asin(math.sqrt(u)) / math.pi if kind == "cosine" else u
        else:
            raise ValueError(spacing)
        grid.append(round(t * T))
    return grid


def checked_model(kind, folder, fingerprint, real):
    train = json.loads((folder / "train.json").read_text())
    meta = train["settings"]
    ref = json.loads((folder / "evaluation.json").read_text())
    sha = hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest()
    model = load(folder / "model.pt")
    if not (
        meta["schedule"] == ref["schedule"] == model.schedule_name == kind
        and meta["split"] == ref["split"] == "mirror"
        and meta["train_sha256"] == ref["train_sha256"] == fingerprint
        and sha == train["model_sha256"] == ref["model_sha256"]
        and meta["seed"] == 201
        and meta["steps"] == 12000
        and ref["seed"] == SEEDS[0]
        and ref["n"] == N
        and ref["probe_seed"] == 31415
        and real["hits"] == ref["real"]["hits"]
    ):
        raise ValueError(f"Checkpoint, split, or evaluation mismatch for {kind}")
    base = next(
        r
        for r in ref["rows"]
        if (r["alg"], r["steps"], r["cfg"]) == ("ddim", STEPS, CFG)
    )
    return model, sha, base


@torch.inference_mode()
def draw(model, noise, grid):
    return torch.stack(
        [
            torch.cat(
                [
                    generate(model, b, c.expand(len(b), -1), STEPS, CFG, grid=grid)
                    for b in noise.split(32)
                ]
            )
            for c in torch.eye(len(CLASSES))
        ]
    )


def compare(pred):
    """Tensor dimensions are class and independent noise index, shared across grids."""
    target = torch.arange(len(CLASSES))[:, None]
    v, a = (pred[grid] == target for grid in ("variance", "angle"))
    gained, lost = (a & ~v).sum(1), (v & ~a).sum(1)
    return {
        "n": v.numel(),
        "variance_hits": int(v.sum()),
        "angle_hits": int(a.sum()),
        "gained": gained.tolist(),
        "lost": lost.tolist(),
        "delta_by_class": (gained - lost).tolist(),
        "delta_pp": 100 * int(a.sum() - v.sum()) / v.numel(),
    }


@torch.inference_mode()
def run(models, clf, x, out, report):
    noises = [
        torch.randn(N, 16, 16, 3, generator=torch.Generator().manual_seed(seed))
        for seed in SEEDS
    ]
    report["noise_sha256"] = [
        hashlib.sha256(z.numpy().tobytes()).hexdigest() for z in noises
    ]
    preds = {kind: {} for kind in MODELS}
    # First replay both of the original configurations before crossing the grids.
    for baseline in (True, False):
        for kind, (model, sha, base) in models.items():
            grid_name = (
                ORIGINAL[kind]
                if baseline
                else ("angle" if kind == "linear-variance" else "variance")
            )
            grid = nodes(kind, grid_name)
            samples = draw(model, noises[0], grid)
            original = stats(clf, samples, x)
            if baseline:
                if not torch.equal(samples, draw(model, noises[0], None)):
                    raise ValueError(
                        "Explicit nodes do not reproduce the default sampler"
                    )
                if (
                    original["hits"] != base["hits"]
                    or abs(original["diversity"] - base["diversity"]) > 1e-6
                ):
                    raise ValueError(f"Report baseline mismatch for {kind}")
            print(
                kind,
                grid_name,
                grid,
                original["hits"],
                sum(original["hits"]),
                flush=True,
            )
            grid_png(
                out / f"{kind}-{grid_name}.png", samples[:, :8].flatten(0, 1), 8, 6, 4
            )
            preds[kind][grid_name] = []
            for z in [samples] + [draw(model, n, grid) for n in noises[1:]]:
                preds[kind][grid_name].append(
                    torch.stack([clf(g.permute(0, 3, 1, 2)).argmax(1) for g in z])
                )
            report["cells"].append(
                {
                    "schedule": kind,
                    "model_sha256": sha,
                    "spacing": grid_name,
                    "nodes": grid,
                    "original_grid": baseline,
                    "report_noise": original,
                }
            )
    fields = [(k, g) for k in MODELS for g in ("variance", "angle")]
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["noise_seed", "index", "target"] + [k + "_" + g for k, g in fields]
        )
        for b, seed in enumerate(SEEDS):
            for i in range(N):
                for c, label in enumerate(CLASSES):
                    writer.writerow(
                        [seed, i, label]
                        + [CLASSES[int(preds[k][g][b][c, i])] for k, g in fields]
                    )
    for k, pair in preds.items():
        rows = {
            str(seed): compare({g: p[i] for g, p in pair.items()})
            for i, seed in enumerate(SEEDS)
        }
        rows["fresh_only"] = compare(
            {g: torch.cat(p[1:], dim=1) for g, p in pair.items()}
        )
        report["paired"][k] = rows
        print(k, rows, flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("run/grid"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    (x, y), (vx, vy) = dataset(args.data)
    fingerprint = split_fingerprint(x, y)
    clf = fit_probe(x, y)
    real = stats(clf, [vx[vy[:, i] == 1] for i in range(len(CLASSES))], x)
    models = {k: checked_model(k, f, fingerprint, real) for k, f in MODELS.items()}
    report = {
        "train_sha256": fingerprint,
        "split": "mirror",
        "torch": str(torch.__version__),
        "classes": CLASSES,
        "train_seed": 201,
        "probe_seed": 31415,
        "real": real,
        "steps": STEPS,
        "cfg": CFG,
        "n_per_class": N,
        "report_seed": SEEDS[0],
        "fresh_seeds": SEEDS[1:],
        "cells": [],
        "paired": {},
    }
    run(models, clf, x, args.out, report)


if __name__ == "__main__":
    main()
