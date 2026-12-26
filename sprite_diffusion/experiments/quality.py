"""Rescore the four replication pairs with a Gaussian kernel and pixel metrics."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from sprite_diffusion.diffusion import dataset, split_fingerprint
from sprite_diffusion.evaluate import fit_probe
from sprite_diffusion.experiments.nodes import noise
from sprite_diffusion.experiments.replication import checked_model, sample_paths, sha
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.schedules import LABELS, MODELS, NOISE, SEEDS, design, schedule

ARCHIVE = RESULTS / "robust"
METRICS = ("spread", "nearest", "copies", "energy")
RIDGE = 0.1


def flat(x):
    return (x.flatten(1) + 1) / 2


def within(x):
    return (torch.pdist(x) / x.shape[1] ** 0.5).mean()


class Evaluators:
    def __init__(self, x, y, vx, vy):
        self.cnn = fit_probe(x, y)
        self.ref = flat(torch.cat((x, x.flip(2))))
        self.known = {row.tobytes() for row in self.ref.mul(255).round().byte().numpy()}
        self.real = [flat(vx[vy[:, j] == 1]) for j in range(len(LABELS))]
        self.internal = [within(r) * (len(r) - 1) / len(r) for r in self.real]
        # The bandwidth and all coefficients depend solely on training data.
        self.width = torch.pdist(flat(x).double()).square().median().item()
        labels = y.repeat(2, 1).double()
        weights_ratio = labels.mean(0)[labels.argmax(1)] * len(LABELS)
        kernel = self.kernel(torch.cdist(self.ref.double(), self.ref.double()))
        kernel.diagonal().add_(RIDGE * weights_ratio)
        self.alpha = torch.linalg.solve(kernel, labels)

    def kernel(self, d):
        return torch.exp(-d.square() / self.width)

    def outputs(self, g):
        first = self.cnn(g.permute(0, 3, 1, 2)).argmax(1)
        d = torch.cdist(flat(g), self.ref)
        second = (self.kernel(d.double()) @ self.alpha).argmax(1)
        return first, second, d.amin(1) / self.ref.shape[1] ** 0.5

    def stats(self, g, c):
        first, second, nearest = self.outputs(g)
        x = flat(g)
        copies = sum(
            row.tobytes() in self.known for row in x.mul(255).round().byte().numpy()
        )
        spread = within(x)
        cross = torch.cdist(x, self.real[c]).mean() / x.shape[1] ** 0.5
        energy = 2 * cross - spread * (len(x) - 1) / len(x) - self.internal[c]
        return (
            first.byte().numpy(),
            second.byte().numpy(),
            [float(spread), float(nearest.mean()), copies, float(energy)],
        )

    @torch.inference_mode()
    def heldout(self, vx, vy):
        cms = [[], []]
        rms = []
        nn = []
        for j, r in enumerate(self.real):
            first, second, dist = self.outputs(vx[vy[:, j] == 1])
            for matrix, val in zip(cms, [first, second], strict=True):
                matrix.append(val.bincount(minlength=len(LABELS)).tolist())
            rms.append(float(within(r)))
            nn.append(float(dist.mean()))
        return {
            "cnn_confusion": cms[0],
            "kernel_confusion": cms[1],
            "class_rms": rms,
            "class_nearest": nn,
        }


def setup(probe, models):
    global evaluator, nets
    evaluator = probe
    nets = models
    torch.set_num_threads(1)


@torch.inference_mode()
def evaluate(job):
    seed, kind, b = job
    net = nets[seed, kind]
    z = noise(NOISE[b])
    with np.load(ARCHIVE / f"{seed}-{kind}.npz", allow_pickle=False) as a:
        labels = a["predictions"][b]
        rms = a["rms"][b]
    pred = np.empty_like(labels)
    score = np.empty((*labels.shape[:-1], len(METRICS)))
    for c, row in enumerate(torch.eye(len(LABELS))):
        paths = torch.cat([sample_paths(net, j, row) for j in z.split(32)], dim=1)
        for i, samples in enumerate(paths):
            first, pred[i, c], score[i, c] = evaluator.stats(samples, c)
            if (
                not np.array_equal(first, labels[i, c])
                or abs(score[i, c, 0] - rms[i, c]) > 1e-6
            ):
                raise ValueError(f"Replication mismatch: {job}, {c}, {i}")
    print("Checked", job, "requests", pred.size, flush=True)
    return seed, kind, b, pred, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("run/quality"))
    p.add_argument("--data", default="data")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    (x, y), (vx, vy) = dataset(args.data)
    meta = json.loads((ARCHIVE / "protocol.json").read_text())
    fp = split_fingerprint(x, y)
    if (
        fp != meta["train_sha256"]
        or any(meta[k] != v for k, v in design().items())
        or [sha(noise(s).numpy().tobytes()) for s in NOISE] != meta["noise_sha256"]
    ):
        raise ValueError("Replication protocol mismatch")
    jobs = []
    models = {}
    src = {}
    for seed in SEEDS[1:]:
        for m in MODELS:
            net, h = checked_model(
                ARCHIVE / "models" / str(seed) / m, seed, m, fp, vx, vy
            )
            models[seed, m] = net
            path = ARCHIVE / f"{seed}-{m}.npz"
            src[path.name] = sha(path.read_bytes())
            with np.load(path, allow_pickle=False) as a:
                if (
                    str(a["model_sha256"]) != h
                    or a["names"].tolist() != list(schedule(m))
                    or str(a["protocol_sha256"])
                    != sha((ARCHIVE / "protocol.json").read_bytes())
                ):
                    raise ValueError("Changed checkpoint or grid")
            jobs.extend((seed, m, b) for b in range(len(NOISE)))
    probe = Evaluators(x, y, vx, vy)
    info = probe.heldout(vx, vy)
    print(info, flush=True)
    if np.diag(info["cnn_confusion"]).tolist() != meta["probe_hits"]:
        raise ValueError("Different reference CNN")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    info.update(
        {
            "source_sha256": src,
            "training_sha256": fp,
            "kernel_width": probe.width,
            "ridge": RIDGE,
            "metrics": list(METRICS),
            "torch": str(torch.__version__),
            "classes": list(LABELS),
            "noise": list(NOISE),
            "seed_pairs": list(SEEDS[1:]),
            "probe_alpha_sha256": sha(probe.alpha.numpy().tobytes()),
        }
    )
    protocol = out / "evaluation.json"
    if protocol.exists() and json.loads(protocol.read_text()) != info:
        raise ValueError("Use an empty output directory for a different evaluation")
    protocol.write_text(json.dumps(info, indent=2) + "\n")
    token = sha(protocol.read_bytes())
    todo = [k for k in jobs if not (out / f"{k[0]}-{k[1]}.npz").exists()]

    def record(rows):
        block = {}
        for s, m, b, pr, st in rows:
            key = s, m
            batch = block.setdefault(key, {})
            batch[b] = (pr, st)
            if len(batch) == len(NOISE):
                file = out / f"{s}-{m}.npz"
                tmp = file.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    predictions=np.stack([batch[i][0] for i in range(len(NOISE))]),
                    metrics=np.stack([batch[i][1] for i in range(len(NOISE))]),
                    source_sha256=src[file.name],
                    evaluation_sha256=token,
                )
                tmp.replace(file)
                del block[key]
                print("Saved", file, flush=True)
        if block:
            raise ValueError("Incomplete score files")

    if args.jobs == 1:
        setup(probe, models)
        record(map(evaluate, todo))
    elif todo:
        with ProcessPoolExecutor(
            args.jobs,
            mp_context=mp.get_context("spawn"),
            initializer=setup,
            initargs=(probe, models),
        ) as pool:
            record(pool.map(evaluate, todo))


if __name__ == "__main__":
    main()
