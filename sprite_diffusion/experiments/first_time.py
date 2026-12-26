"""Five-step DDIM. Move the first interior time only, then test on new noise."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch

from sprite_diffusion.analysis.nodes import write_csv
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
)
from sprite_diffusion.experiments.nodes import noise
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.sample import grid_png

TIMES = range(61, 100)
# Freeze confirmation noise and selection rule before evaluating the scan.
TEST = list(range(820100, 820108))
FIXED = (80, 90, 99)
ANCHORS = {
    ("linear-variance", 80): 0,
    ("linear-variance", 90): 1,
    ("cosine", 70): 14,
    ("cosine", 80): 15,
}


def setup(models, probe):
    global networks, cnn
    torch.set_num_threads(1)
    networks, cnn = models, probe


@torch.inference_mode()
def run_one(job):
    kind, time, seeds, folder = job
    grid = [100, time, 60, 40, 20, 0]
    out = []
    for seed in seeds:
        samples = draw(networks[kind], noise(seed), grid)
        if seed == SEEDS[0] and time in (61, 70, 80, 90, 95, 99):
            grid_png(
                folder / f"{kind}-{time}.png", samples[:, :8].flatten(0, 1), 8, 6, 4
            )
        preds = torch.stack([cnn(g.permute(0, 3, 1, 2)).argmax(1) for g in samples])
        hits = (preds == torch.arange(len(CLASSES))[:, None]).sum(1).tolist()
        rms = [
            (torch.pdist((g.flatten(1) + 1) / 2) / (g[0].numel() ** 0.5)).mean().item()
            for g in samples
        ]
        out.append((seed, preds.tolist(), hits, sum(rms) / len(rms)))
    print(kind, time, seeds[0], [sum(row[2]) for row in out], flush=True)
    return kind, time, out


def refs():
    with (RESULTS / "nodes" / "predictions.csv").open() as f:
        records = list(csv.DictReader(f))
    source = {}
    for key, mask in ANCHORS.items():
        field = f"{key[0]}_{mask:02d}"
        source[key] = {
            (
                int(row["noise_seed"]),
                CLASSES.index(row["target"]),
                int(row["index"]),
            ): CLASSES.index(row[field])
            for row in records
        }
    return source


def run(folder, models, probe, meta, jobs):
    batches = []
    predictions = {}
    prior = refs()

    def record(rows):
        for k, t, block in rows:
            for seed, pred, hits, spread in block:
                predictions[k, t, seed] = pred
                batches.append(
                    {
                        "model": k,
                        "t": t,
                        "seed": seed,
                        "hits": sum(hits),
                        "n": len(CLASSES) * N,
                        **dict(zip(CLASSES, hits, strict=True)),
                        "within_class_rms": spread,
                    }
                )
                if (k, t) in ANCHORS and seed in SEEDS:
                    check = prior[k, t]
                    if any(
                        check[seed, c, i] != y
                        for c, row in enumerate(pred)
                        for i, y in enumerate(row)
                    ):
                        raise ValueError(
                            f"Prior labels failed to replay: {k}, {t}, {seed}"
                        )
        write_csv(folder / "batches.csv", batches)

    if jobs == 1:
        setup(models, probe)
        engine = nullcontext()
    else:
        engine = ProcessPoolExecutor(
            jobs,
            mp_context=mp.get_context("spawn"),
            initializer=setup,
            initargs=(models, probe),
        )
    with engine as pool:
        distribute = pool.map if pool else map
        record(distribute(run_one, [(k, t, SEEDS, folder) for k, t in ANCHORS]))
        print("All four anchors match Experiment 2.", flush=True)
        # Coarse coverage first. Every integer is evaluated exactly once per model.
        order = sorted(TIMES, key=lambda t: (t % 5 != 0, t % 2, t))
        todo = [
            (k, t, SEEDS, folder)
            for t in order
            for k in MODELS
            if (k, t) not in ANCHORS
        ]
        record(distribute(run_one, todo))
        selected = {}
        ties = {}
        for k in models:
            scores = {
                t: sum(
                    row["hits"]
                    for row in batches
                    if row["model"] == k and row["t"] == t and row["seed"] in SEEDS[1:]
                )
                for t in TIMES
            }
            ties[k] = [t for t in TIMES if scores[t] == max(scores.values())]
            selected[k] = min(ties[k])
        print("Selection locked", selected, ties, flush=True)
        meta.update({"selected": selected, "all_maximizers": ties})
        (folder / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        record(
            distribute(
                run_one,
                [
                    (k, t, TEST, folder)
                    for k in MODELS
                    for t in sorted(set(FIXED) | {selected[k]})
                ],
            )
        )
    # One record per model, paired noise vector and target. Only evaluated cells have entries.
    for phase, seeds in [("scan", SEEDS), ("confirmation", TEST)]:
        with (folder / f"{phase}_predictions.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if phase == "scan":
                w.writerow(
                    ["model", "seed", "index", "target"] + [f"t{t}" for t in TIMES]
                )
            else:
                w.writerow(
                    [
                        "model",
                        "seed",
                        "index",
                        "target",
                        "t80",
                        "t90",
                        "t99",
                        "selected",
                    ]
                )
            for k in MODELS:
                columns = TIMES if phase == "scan" else [*FIXED, selected[k]]
                for seed in seeds:
                    for i in range(N):
                        for c, lab in enumerate(CLASSES):
                            w.writerow(
                                [k, seed, i, lab]
                                + [
                                    CLASSES[predictions[k, t, seed][c][i]]
                                    for t in columns
                                ]
                            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("run/first-time"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ref = json.loads((RESULTS / "nodes" / "protocol.json").read_text())
    (x, y), (vx, vy) = dataset(args.data)
    clf = fit_probe(x, y)
    real = stats(clf, [vx[vy[:, i] == 1] for i in range(len(CLASSES))], x)
    fp = split_fingerprint(x, y)
    models = {}
    shas = {}
    for k, f in MODELS.items():
        models[k], shas[k], _ = checked_model(k, f, fp, real)
    hashes = [
        hashlib.sha256(noise(s).numpy().tobytes()).hexdigest() for s in SEEDS + TEST
    ]
    if not (
        shas == ref["model_sha256"]
        and hashes[: len(SEEDS)] == ref["noise_sha256"]
        and len(set(hashes)) == len(SEEDS + TEST)
        and fp == ref["train_sha256"]
        and STEPS == ref["steps"] == 5
        and CFG == ref["cfg"] == 1.5
        and SEEDS == ref["seeds"]
        and ref["heldout_hits"] == real["hits"]
    ):
        raise ValueError("Model, data, or evaluation mismatch with Experiment 2")
    meta = {
        "model_sha256": shas,
        "training_seed": 201,
        "train_sha256": fp,
        "split": "mirror",
        "probe_seed": 31415,
        "probe_hits": real["hits"],
        "classes": CLASSES,
        "torch": str(torch.__version__),
        "grid": [100, "t", 60, 40, 20, 0],
        "times": list(TIMES),
        "cfg": CFG,
        "n_per_class": N,
        "report": SEEDS[0],
        "scan": SEEDS[1:],
        "confirmation": TEST,
        "noise_sha256": dict(zip(SEEDS + TEST, hashes, strict=True)),
        "confirmation_fixed": FIXED,
        "selection": "Maximum pooled CNN matches on scan seeds only, smallest t breaks ties.",
    }
    run(args.out, models, clf, meta, args.jobs)


if __name__ == "__main__":
    main()
