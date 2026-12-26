"""Replicate the five-step studies and compare three grids at five DDIM budgets."""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from sprite_diffusion.diffusion import CLASSES, T, dataset, loss, split_fingerprint
from sprite_diffusion.evaluate import fit_probe
from sprite_diffusion.experiments.grids import MODELS as ORIGINAL
from sprite_diffusion.experiments.nodes import grid as old_grid
from sprite_diffusion.experiments.nodes import noise
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.sample import generate, load
from sprite_diffusion.schedules import (
    BUDGETS,
    CFG,
    LABELS,
    MODELS,
    NOISE,
    SEEDS,
    N,
    design,
    schedule,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def folder(models, seed, kind):
    return ORIGINAL[kind] if seed == SEEDS[0] else models / str(seed) / kind


@torch.inference_mode()
def checked_model(directory, seed, kind, fingerprint, vx, vy):
    info = json.loads((directory / "train.json").read_text())
    expected = json.loads((ORIGINAL[kind] / "train.json").read_text())["settings"]
    record = info["settings"]
    expected = {**expected, "seed": seed, "schedule": kind, "train_sha256": fingerprint}
    for key, value in expected.items():
        if key not in ("torch", "processor", "system") and record.get(key) != value:
            raise ValueError(f"{directory} has unexpected {key}")
    path = directory / "model.pt"
    checksum = sha(path.read_bytes())
    last = info["history"][-1]
    if (
        info["model_sha256"] != checksum
        or record["steps"] != 12000
        or last["step"] != 12000
        or torch.load(path, weights_only=True, map_location="cpu")["step"] != 12000
    ):
        raise ValueError(f"Incomplete checkpoint: {path}")
    net = load(path)
    g = torch.Generator().manual_seed(837)
    vt = torch.randint(1, T + 1, (len(vx),), generator=g).float() / T
    ve = torch.randn(vx.shape, generator=g)
    score = loss(net, vx, vy, vt, ve, kind).item()
    if net.schedule_name != kind or not math.isclose(
        last["heldout"], score, abs_tol=1e-5
    ):
        raise ValueError(f"Validation mismatch: {path}")
    print("Verified", seed, kind, round(score, 6), flush=True)
    return net, checksum


def setup(models, probe):
    global nets, cnn
    torch.set_num_threads(1)
    nets = models
    cnn = probe


@torch.inference_mode()
def draw(net, z, path):
    groups = []
    for c in torch.eye(len(LABELS)):
        groups.append(
            torch.cat(
                [
                    generate(
                        net, b, c.expand(len(b), -1), len(path) - 1, CFG, grid=path
                    )
                    for b in z.split(32)
                ]
            )
        )
    return torch.stack(groups)


@torch.inference_mode()
def predictions(samples):
    return (
        torch.stack([cnn(g.permute(0, 3, 1, 2)).argmax(1) for g in samples])
        .byte()
        .numpy()
    )


@torch.inference_mode()
def sample_paths(net, z, label, *, verify=False, grids=None):
    """Memoize common deterministic calls for just one fixed noise and label batch."""
    cache = {}
    outputs = []
    context = label.expand(len(z), -1)
    if grids is None:
        grids = [spec["grid"] for spec in schedule(net.schedule_name).values()]
    for grid in grids:
        call = 0

        def reuse(x, t, c, grid=grid):
            nonlocal call
            # generate calls the network once per update. At update i the state
            # depends only on the times visited so far, including the current one.
            call += 1
            key = tuple(grid[:call])
            if key not in cache:
                cache[key] = net(x, t, c)
            return cache[key]

        reuse.schedule_name = net.schedule_name
        y = generate(reuse, z, context, len(grid) - 1, CFG, grid=grid)
        if call != len(grid) - 1:
            raise ValueError("Unexpected sampler call order")
        if verify and not torch.equal(
            y, generate(net, z, context, len(grid) - 1, CFG, grid=grid)
        ):
            raise ValueError(f"Prefix sharing changed output for {grid}")
        outputs.append(y)
    return torch.stack(outputs)


@torch.inference_mode()
def run_batch(job):
    seed, kind, s = job
    z = noise(s)
    data = []
    spread = []
    runs = torch.stack(
        [
            torch.cat(
                [sample_paths(nets[seed, kind], b, label) for b in z.split(32)], dim=1
            )
            for label in torch.eye(len(LABELS))
        ],
        dim=1,
    )
    for images in runs:
        data.append(predictions(images))
        spread.append(
            [
                (torch.pdist((g.flatten(1) + 1) / 2) / math.sqrt(g[0].numel()))
                .mean()
                .item()
                for g in images
            ]
        )
    print("Scored", seed, kind, s, len(data), "grids", flush=True)
    return seed, kind, s, np.stack(data), np.asarray(spread)


def replay():
    """Check both schedules against the old masks plus one paired prediction batch."""
    with (RESULTS / "nodes" / "predictions.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["noise_seed"] == "20100"]
    if len(rows) != N * len(LABELS):
        raise ValueError("Invalid reference")
    for kind in MODELS:
        by_name = {a: p["grid"] for p in schedule(kind).values() for a in p["aliases"]}
        for b in BUDGETS:
            if (
                by_name[f"time_{b}"]
                != torch.linspace(T, 0, b + 1).round().int().tolist()
            ):
                raise ValueError("Default grid differs from the sampler")
        for mask in range(16):
            if by_name[f"mask_{mask:02d}"] != old_grid(kind, mask):
                raise ValueError("Grid differs from Experiment 2")
        for mask in (0, 15):
            pred = predictions(
                draw(nets[201, kind], noise(20100), old_grid(kind, mask))
            )
            if any(
                LABELS[pred[LABELS.index(r["target"]), int(r["index"])]]
                != r[f"{kind}_{mask:02d}"]
                for r in rows
            ):
                raise ValueError("Replay mismatch")
    print("Replayed 2,560 earlier labels and verified all masks", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path, default=Path("run/robust"))
    p.add_argument("--models", type=Path, default=RESULTS / "robust" / "models")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("Provide positive jobs and distinct seeds.")
    torch.set_num_threads(1)
    (x, y), (vx, vy) = dataset(args.data)
    fp = split_fingerprint(x, y)
    ref = json.loads((RESULTS / "first-time" / "protocol.json").read_text())
    if (
        fp != ref["train_sha256"]
        or tuple(CLASSES) != LABELS
        or noise(NOISE[0]).shape[0] != N
        or set(NOISE) & set(map(int, ref["noise_sha256"]))
        or ref["selected"] != design()["selected_first"]
    ):
        raise ValueError("Design mismatch")
    models = {}
    hashes = {}
    for seed in sorted(set(args.seeds) | {201}):
        for kind in MODELS:
            key = seed, kind
            models[key], hashes[key] = checked_model(
                folder(args.models, seed, kind), seed, kind, fp, vx, vy
            )
            if seed == 201 and hashes[key] != ref["model_sha256"][kind]:
                raise ValueError("Unexpected original weights")
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate checkpoints")
    probe = fit_probe(x, y)
    setup(models, probe)
    with torch.inference_mode():
        hits = [
            int((probe(vx[vy[:, i] == 1].permute(0, 3, 1, 2)).argmax(1) == i).sum())
            for i in range(len(LABELS))
        ]
    if hits != ref["probe_hits"]:
        raise ValueError("Probe mismatch")
    replay()
    noise_sha = [sha(noise(s).numpy().tobytes()) for s in NOISE]
    if len(set(noise_sha)) != len(NOISE) or set(noise_sha) & set(
        ref["noise_sha256"].values()
    ):
        raise ValueError("Repeated noise")
    protocol = {
        **design(),
        "train_sha256": fp,
        "noise_sha256": noise_sha,
        "probe_hits": hits,
        "probe_sha256": sha(
            b"".join(t.numpy().tobytes() for t in probe.state_dict().values())
        ),
        "torch": str(torch.__version__),
    }
    if args.verify_only:
        for kind in MODELS:
            sample_paths(
                nets[201, kind],
                noise(NOISE[0])[:32],
                torch.eye(len(LABELS))[3],
                verify=True,
            )
        print("Verified all 53 paths bit for bit against independent sampler calls.")
        return
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    config = out / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != protocol:
        raise ValueError("Refusing to mix different protocols")
    config.write_text(json.dumps(protocol, indent=2) + "\n")
    digest = sha(config.read_bytes())
    todo = []
    partial = {}
    for seed in args.seeds:
        for kind in MODELS:
            dst = out / f"{seed}-{kind}.npz"
            if dst.exists():
                with np.load(dst, allow_pickle=False) as saved:
                    if (
                        str(saved["protocol_sha256"]) != digest
                        or str(saved["model_sha256"]) != hashes[seed, kind]
                    ):
                        raise ValueError(f"Inconsistent results at {dst}")
                continue
            partial[seed, kind] = {}
            todo.extend((seed, kind, s) for s in NOISE)

    def store(rows):
        for seed, kind, s, pred, rms in rows:
            block = partial[seed, kind]
            block[s] = (pred, rms)
            if len(block) == len(NOISE):
                dest = out / f"{seed}-{kind}.npz"
                temp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temp,
                    predictions=np.stack([block[j][0] for j in NOISE]),
                    rms=np.stack([block[j][1] for j in NOISE]),
                    names=list(schedule(kind)),
                    noise_seeds=NOISE,
                    training_seed=seed,
                    model=kind,
                    model_sha256=hashes[seed, kind],
                    protocol_sha256=digest,
                )
                temp.replace(dest)
                del partial[seed, kind]
                print("Saved", dest, flush=True)

    if args.jobs == 1:
        store(map(run_batch, todo))
    elif todo:
        with ProcessPoolExecutor(
            args.jobs,
            mp_context=mp.get_context("spawn"),
            initializer=setup,
            initargs=(models, probe),
        ) as pool:
            store(pool.map(run_batch, todo))
    if partial:
        raise ValueError("Incomplete run")


if __name__ == "__main__":
    main()
