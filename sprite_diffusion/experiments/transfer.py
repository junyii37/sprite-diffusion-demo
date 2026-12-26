"""Evaluate the same 16 five-step DDIM grids on digits and clothing."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from sprite_diffusion.diffusion import T, loss, split_fingerprint
from sprite_diffusion.evaluate import fit_probe, make_probe
from sprite_diffusion.experiments.nodes import grid, noise
from sprite_diffusion.experiments.quality import flat, within
from sprite_diffusion.experiments.replication import sample_paths, sha
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.sample import grid_png, load
from sprite_diffusion.schedules import CFG, MODELS, NOISE, N
from sprite_diffusion.transfer_data import SOURCES, transfer_data

ROOT = RESULTS / "transfer"


def probe_for(name, data, out):
    (x, y), (vx, vy) = transfer_data(data, name)
    clf = fit_probe(x, y, flips=False)
    with torch.no_grad():
        labels = clf(vx.permute(0, 3, 1, 2)).argmax(1)
        cm = torch.bincount(10 * vy.argmax(1) + labels, minlength=100).reshape(10, 10)
    target = out / name
    target.mkdir(parents=True, exist_ok=True)
    file = target / "probe.pt"
    torch.save(clf.state_dict(), file)
    info = {
        "dataset": name,
        "train": split_fingerprint(x, y),
        "test": split_fingerprint(vx, vy),
        "probe_sha256": sha(file.read_bytes()),
        "probe_seed": 31415,
        "test_confusion": cm.tolist(),
        "noise": list(NOISE),
        "noise_sha256": [sha(noise(s).numpy().tobytes()) for s in NOISE],
        "draws_per_batch": N,
        "guidance": CFG,
        "training_seed": 206,
        "paths": {m: [grid(m, i) for i in range(16)] for m in MODELS},
    }
    (target / "protocol.json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, "real hits", cm.trace().item(), "/", len(vy), flush=True)


def run_job(task):
    torch.set_num_threads(1)
    probe_for(*task)


def score_job(task):
    torch.set_num_threads(1)
    name, kind, data, models, out = task
    folder = models / name / kind
    dest = out / name
    (x, y), (vx, vy) = transfer_data(data, name)
    spec = json.loads((dest / "protocol.json").read_text())
    meta = json.loads((folder / "train.json").read_text())
    settings = meta["settings"]
    path = folder / "model.pt"
    probe = dest / "probe.pt"
    grids = spec["paths"][kind]
    if not (
        settings["seed"] == spec["training_seed"] == 206
        and settings["split"] == name + "-balanced"
        and settings["steps"] == meta["history"][-1]["step"] == 12000
        and settings["train_sha256"] == split_fingerprint(x, y) == spec["train"]
        and split_fingerprint(vx, vy) == spec["test"]
        and sha(probe.read_bytes()) == spec["probe_sha256"]
        and meta["model_sha256"] == sha(path.read_bytes())
        and settings["schedule"] == kind
        and grids == [grid(kind, i) for i in range(16)]
        and spec["noise"] == list(NOISE)
        and spec["guidance"] == CFG
        and spec["noise_sha256"] == [sha(noise(s).numpy().tobytes()) for s in NOISE]
    ):
        raise ValueError(f"Run mismatch in {folder}")
    net = load(path)
    if net.classes != 10 or net.schedule_name != kind:
        raise ValueError("Wrong checkpoint")
    cnn = make_probe(10)
    cnn.load_state_dict(torch.load(probe, weights_only=True, map_location="cpu"))
    cnn = cnn.to(memory_format=torch.channels_last).eval()
    g = torch.Generator().manual_seed(837)
    t = torch.randint(1, T + 1, (len(vx),), generator=g).float() / T
    eps = torch.randn(vx.shape, generator=g)
    with torch.inference_mode():
        if (
            abs(loss(net, vx, vy, t, eps, kind).item() - meta["history"][-1]["heldout"])
            > 1e-5
        ):
            raise ValueError("Held-out loss mismatch")
        pred = cnn(vx.permute(0, 3, 1, 2)).argmax(1)
        if (
            torch.bincount(10 * vy.argmax(1) + pred, minlength=100)
            .reshape(10, 10)
            .tolist()
            != spec["test_confusion"]
        ):
            raise ValueError("Real confusion mismatch")
        predictions, metrics, examples = score(net, cnn, grids, vx, vy)
    np.savez_compressed(
        dest / (kind + ".npz"),
        predictions=predictions,
        metrics=metrics,
        protocol_sha256=sha((dest / "protocol.json").read_bytes()),
        model_sha256=meta["model_sha256"],
    )
    grid_png(
        dest / (kind + ".png"),
        torch.stack(examples).transpose(0, 1).flatten(0, 1),
        10,
        6,
        4,
    )
    print(name, kind, predictions.size, "requests", flush=True)


@torch.inference_mode()
def score(net, cnn, grids, vx, vy):
    labels = np.empty((len(NOISE), 16, 10, N), dtype=np.uint8)
    metrics = np.empty((*labels.shape[:-1], 2))
    examples = []
    panel = [noise(s) for s in NOISE]
    for c, context in enumerate(torch.eye(10)):
        real = flat(vx[vy[:, c] == 1])
        internal = within(real) * (len(real) - 1) / len(real)
        for b, z in enumerate(panel):
            groups = torch.cat(
                [
                    sample_paths(
                        net, part, context, grids=grids, verify=(c == b == i == 0)
                    )
                    for i, part in enumerate(z.split(32))
                ],
                dim=1,
            )
            if b == 0:
                examples.append(groups[[0, 1, 15], 0])
            for i, samples in enumerate(groups):
                labels[b, i, c] = (
                    cnn(samples.permute(0, 3, 1, 2)).argmax(1).byte().numpy()
                )
                u = flat(samples)
                spread = within(u)
                cross = torch.cdist(u, real).mean() / u.shape[1] ** 0.5
                energy = 2 * cross - (N - 1) / N * spread - internal
                metrics[b, i, c] = [spread.item(), energy.item()]
    return labels, metrics, examples


def run(fn, tasks, jobs):
    if jobs == 1:
        for task in tasks:
            fn(task)
    else:
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(fn, tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("run/transfer"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--stage", choices=("all", "prepare", "score"), default="all")
    args = p.parse_args()
    if args.stage != "score":
        run(
            run_job,
            [(name, args.data, args.out) for name in SOURCES],
            min(2, args.jobs),
        )
    if args.stage != "prepare":
        run(
            score_job,
            [
                (name, m, args.data, args.models, args.out)
                for name in SOURCES
                for m in MODELS
            ],
            min(4, args.jobs),
        )
