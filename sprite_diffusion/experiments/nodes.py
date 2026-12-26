"""Enumerate all single- and multi-node changes to the five-step DDIM grid."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from sprite_diffusion.diffusion import CLASSES, dataset, split_fingerprint
from sprite_diffusion.evaluate import fit_probe, stats
from sprite_diffusion.experiments.grids import (
    CFG,
    MODELS,
    SEEDS,
    STEPS,
    N,
    checked_model,
    draw,
    nodes,
)
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.sample import grid_png


def grid(kind, mask):
    """Bit 0 switches the first interior time encountered on the reverse path."""
    v, a = nodes(kind, "variance"), nodes(kind, "angle")
    return (
        [v[0]] + [a[j + 1] if mask & (1 << j) else v[j + 1] for j in range(4)] + [v[-1]]
    )


def setup(models, clf):
    global networks, probe
    torch.set_num_threads(1)
    networks, probe = models, clf


def noise(seed):
    return torch.randn(N, 16, 16, 3, generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def evaluate_grid(job):
    kind, mask, folder = job
    times = grid(kind, mask)
    results = []
    for seed in SEEDS:
        sample = draw(networks[kind], noise(seed), times)
        if seed == SEEDS[0] and mask in [0, 1, 3, 12, 15]:
            grid_png(
                folder / f"{kind}-{mask:02d}.png", sample[:, :8].flatten(0, 1), 8, 6, 4
            )
        pred = torch.stack([probe(g.permute(0, 3, 1, 2)).argmax(1) for g in sample])
        # Same within-class pixel RMS as Experiment 1, measured per noise batch.
        spread = [
            (torch.pdist((g.flatten(1) + 1) / 2) / (g[0].numel() ** 0.5)).mean().item()
            for g in sample
        ]
        results.append((pred.tolist(), spread))
    hits = [
        sum(p == c for c, row in enumerate(labels) for p in row)
        for labels, _ in results
    ]
    print(kind, mask, times, hits, flush=True)
    return kind, mask, results


def verify_endpoints(predictions):
    with (RESULTS / "grid" / "predictions.csv").open() as f:
        ref = list(csv.DictReader(f))
    seen = set()
    for row in ref:
        b, i, c = (
            SEEDS.index(int(row["noise_seed"])),
            int(row["index"]),
            CLASSES.index(row["target"]),
        )
        seen.add((b, i, c))
        for kind in MODELS:
            for mask, name in [(0, "variance"), (15, "angle")]:
                p = predictions[kind, mask][b][0][c][i]
                if row[kind + "_" + name] != CLASSES[p]:
                    raise ValueError(
                        f"Endpoint mismatch: {kind}, {mask}, {b}, {c}, {i}"
                    )
    if len(seen) != len(ref) or len(ref) != N * len(SEEDS) * len(CLASSES):
        raise ValueError("Incomplete reference predictions")


def save(folder, meta, pred):
    fields = [(k, m) for k in MODELS for m in range(16)]
    with (folder / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["noise_seed", "index", "target"] + [f"{k}_{m:02d}" for k, m in fields]
        )
        for b, seed in enumerate(SEEDS):
            for i in range(N):
                for c, name in enumerate(CLASSES):
                    w.writerow(
                        [seed, i, name]
                        + [CLASSES[pred[key][b][0][c][i]] for key in fields]
                    )
    with (folder / "batches.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "model",
                "mask",
                "nodes",
                "seed",
                "hits",
                "n",
                *CLASSES,
                "within_class_rms",
            ]
        )
        for k, m in fields:
            for seed, (labels, spread) in zip(SEEDS, pred[k, m], strict=True):
                hits = [row.count(c) for c, row in enumerate(labels)]
                w.writerow(
                    [
                        k,
                        m,
                        " ".join(map(str, grid(k, m))),
                        seed,
                        sum(hits),
                        len(CLASSES) * N,
                        *hits,
                        sum(spread) / len(spread),
                    ]
                )
    (folder / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("run/nodes"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((RESULTS / "grid" / "metrics.json").read_text())
    (x, y), (vx, vy) = dataset(args.data)
    clf = fit_probe(x, y)
    real = stats(clf, [vx[vy[:, i] == 1] for i in range(len(CLASSES))], x)
    fp = split_fingerprint(x, y)
    models = {}
    shas = {}
    for k, f in MODELS.items():
        models[k], shas[k], _ = checked_model(k, f, fp, real)
        if len({tuple(grid(k, m)) for m in range(16)}) != 16:
            raise ValueError("Duplicate grid")
    hashes = [hashlib.sha256(noise(s).numpy().tobytes()).hexdigest() for s in SEEDS]
    if not (
        hashes == ref["noise_sha256"]
        and ref["train_sha256"] == fp
        and ref["cfg"] == CFG
        and ref["steps"] == STEPS == 5
        and all(shas[r["schedule"]] == r["model_sha256"] for r in ref["cells"])
    ):
        raise ValueError("Protocol mismatch with experiment 1")
    meta = {
        "split": "mirror",
        "train_sha256": fp,
        "model_sha256": shas,
        "training_seed": 201,
        "probe_seed": 31415,
        "heldout_hits": real["hits"],
        "torch": str(torch.__version__),
        "cfg": CFG,
        "steps": STEPS,
        "seeds": SEEDS,
        "noise_sha256": hashes,
        "classes": CLASSES,
        "n_per_class": N,
        "reference_predictions_verified": len(SEEDS) * N * len(CLASSES) * 4,
    }
    jobs = [
        (k, m, args.out)
        for m in [0, 15, 1, 2, 4, 8, 3, 12, 5, 6, 7, 9, 10, 11, 13, 14]
        for k in MODELS
    ]
    if args.jobs == 1:
        setup(models, clf)
        pred = {(k, m): r for k, m, r in map(evaluate_grid, jobs)}
    else:
        with ProcessPoolExecutor(
            args.jobs,
            mp_context=mp.get_context("spawn"),
            initializer=setup,
            initargs=(models, clf),
        ) as pool:
            pred = {(k, m): r for k, m, r in pool.map(evaluate_grid, jobs)}
    verify_endpoints(pred)
    save(args.out, meta, pred)
    print("All endpoint predictions agree with Experiment 1.")


if __name__ == "__main__":
    main()
