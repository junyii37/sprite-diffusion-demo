"""Rebuild the paired node contrasts and Shapley values offline from predictions."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sprite_diffusion.analysis.nodes import contributions, write_csv
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.schedules import CFG, MODELS, NOISE, SEEDS, N, schedule

DATASETS = ("mnist", "fashion")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(kind):
    masks = {
        int(a[5:]): (j, x["grid"])
        for j, x in enumerate(schedule(kind).values())
        for a in x["aliases"]
        if a.startswith("mask_")
    }
    return (
        [masks[i][0] for i in range(16)],
        np.array([masks[i][1] for i in range(16)]),
    )


def scores(logits, n):
    if logits.shape != (4, 16, n, N) or logits.dtype != np.uint8 or logits.max() >= n:
        raise ValueError("Prediction shape or class range mismatch")
    h = logits == np.arange(n)[None, None, :, None]
    return h.mean(axis=(0, 3)) * 100


def attribute(name, seed, kind, metrics, diffs, nodes):
    _, grids = paths(kind)
    key = {"dataset": name, "seed": seed, "model": kind}
    for metric, y in metrics.items():
        if y.shape != (16,) or not np.isfinite(y).all():
            raise ValueError(metric)
        effects = contributions(y.tolist())
        for j in range(4):
            bit = 1 << j
            values = []
            weighted = 0.0
            for i in range(16):
                if i & bit:
                    continue
                k = i | bit
                if np.flatnonzero(grids[i] != grids[k]).tolist() != [j + 1]:
                    raise ValueError("Expected exactly one node to move")
                change = float(y[k] - y[i])
                weighted += change / (4 * math.comb(3, i.bit_count()))
                values.append(change)
                diffs.append(
                    dict(
                        **key,
                        metric=metric,
                        node=j + 1,
                        mask=i,
                        before=" ".join(map(str, grids[i])),
                        after=" ".join(map(str, grids[k])),
                        start=float(y[i]),
                        end=float(y[k]),
                        delta=change,
                    )
                )
            if abs(weighted - effects[j]) > 1e-9:
                raise ValueError("Subset and permutation weights disagree")
            nodes.append(
                dict(
                    **key,
                    metric=metric,
                    node=j + 1,
                    shapley=effects[j],
                    low=min(values),
                    high=max(values),
                    positive=sum(v > 0 for v in values),
                    zero=values.count(0.0),
                    negative=sum(v < 0 for v in values),
                    variance=float(y[0]),
                    angle=float(y[15]),
                    total=float(y[15] - y[0]),
                )
            )


def sprites(out):
    ref = RESULTS / "robust"
    alt = RESULTS / "quality"
    meta = json.loads((alt / "evaluation.json").read_text())
    if meta["metrics"] != ["spread", "nearest", "copies", "energy"]:
        raise ValueError("Pixel measures out of order")
    diffs, nodes = [], []
    for s in SEEDS[1:]:
        for kind in MODELS:
            filename = f"{s}-{kind}.npz"
            ix, _ = paths(kind)
            with np.load(ref / filename) as a, np.load(alt / filename) as b:
                if not (
                    a["names"].tolist() == list(schedule(kind))
                    and str(b["source_sha256"])
                    == sha(ref / filename)
                    == meta["source_sha256"][filename]
                    and str(b["evaluation_sha256"]) == sha(alt / "evaluation.json")
                ):
                    raise ValueError(filename)
                cnn = scores(a["predictions"][:, ix], 5)
                kernel = scores(b["predictions"][:, ix], 5)
                pix = b["metrics"][:, ix].mean(axis=(0, 2))
            metrics = {
                "cnn": cnn.mean(1),
                "kernel": kernel.mean(1),
                "spread": pix[:, 0],
                "energy": pix[:, 3],
                "cnn_no_spell": np.delete(cnn, 3, axis=1).mean(1),
                "kernel_no_spell": np.delete(kernel, 3, axis=1).mean(1),
            }
            attribute("sprites", s, kind, metrics, diffs, nodes)
    with (alt / "nodes.csv").open() as f:
        old = {
            (r["method"], int(r["seed"]), r["model"], int(r["node"])): float(
                r["shapley_pp"]
            )
            for r in csv.DictReader(f)
        }
    for r in nodes:
        if r["metric"] in ("cnn", "kernel"):
            value = old[r["metric"], r["seed"], r["model"], r["node"]]
            if not math.isclose(value, r["shapley"], abs_tol=1e-9):
                raise ValueError("Earlier estimates differ")
    write_csv(out / "sprite_contrasts.csv", diffs)
    write_csv(out / "sprite_nodes.csv", nodes)
    summary = []
    for metric in metrics:
        f = np.array(
            [r["delta"] for r in diffs if r["metric"] == metric and r["node"] == 1]
        )
        rest = [
            abs(r["delta"]) for r in diffs if r["metric"] == metric and r["node"] != 1
        ]
        if len(f) != 64 or len(rest) != 192:
            raise ValueError("Incomplete node comparisons")
        summary.append(
            {
                "metric": metric,
                "first_min": f.min(),
                "first_max": f.max(),
                "others_max": max(rest),
                "positive": (f > 0).sum(),
                "unchanged": (f == 0).sum(),
                "negative": (f < 0).sum(),
            }
        )
        print(metric, "first range", f.min(), f.max(), "others max abs", max(rest))
    write_csv(out / "sprite_ranges.csv", summary)


def transfer_table(out, nodes):
    def signed(x):
        return f"${x:+.3f}$" if round(x, 3) else "$0.000$"

    rows = []
    for dataset, name in zip(DATASETS, ("MNIST", "Fashion-MNIST"), strict=True):
        for kind in MODELS:
            group = [
                r
                for r in nodes
                if (r["dataset"], r["model"], r["metric"]) == (dataset, kind, "cnn")
            ]
            if [r["node"] for r in group] != [1, 2, 3, 4]:
                raise ValueError("Incomplete contribution table")
            first = group[0]
            energy = next(
                r["shapley"]
                for r in nodes
                if (r["dataset"], r["model"], r["metric"], r["node"])
                == (dataset, kind, "energy", 1)
            )
            cells = [
                name,
                kind.replace("-", " ").capitalize(),
                *(signed(r["shapley"]) for r in group),
                signed(first["total"]),
                "$" + f"{energy:+.5f}" + "$",
            ]
            rows.append(" & ".join(cells) + r" \\")
            name = ""
    (out / "transfer.tex").write_text("\n".join(rows) + "\n")


def transfer(out, source, models):
    diffs, nodes, real = [], [], []
    for name in DATASETS:
        folder = source / name
        spec = json.loads((folder / "protocol.json").read_text())
        conf = np.array(spec["test_confusion"])
        if not (
            conf.shape == (10, 10)
            and (conf >= 0).all()
            and (conf.sum(1) == 100).all()
            and spec["dataset"] == name
            and spec["training_seed"] == 206
            and spec["noise"] == list(NOISE)
            and spec["guidance"] == CFG
            and sha(folder / "probe.pt") == spec["probe_sha256"]
        ):
            raise ValueError(f"Invalid protocol for {name}")
        real.append(
            {
                "dataset": name,
                "hits": conf.trace(),
                "count": conf.sum(),
                "accuracy": conf.trace() / 10,
            }
        )
        for kind in MODELS:
            model = models / name / kind
            record = json.loads((model / "train.json").read_text())
            settings = record["settings"]
            _, grids = paths(kind)
            with np.load(folder / (kind + ".npz")) as a:
                if not (
                    str(a["model_sha256"])
                    == record["model_sha256"]
                    == sha(model / "model.pt")
                    and settings["seed"] == 206
                    and settings["train_sha256"] == spec["train"]
                    and settings["schedule"] == kind
                    and settings["split"] == name + "-balanced"
                    and settings["steps"] == record["history"][-1]["step"] == 12000
                    and str(a["protocol_sha256"]) == sha(folder / "protocol.json")
                    and grids.tolist() == spec["paths"][kind]
                    and a["metrics"].shape == (4, 16, 10, 2)
                    and (a["metrics"] >= 0).all()
                    and np.isfinite(a["metrics"]).all()
                ):
                    raise ValueError(f"Archive mismatch for {name}, {kind}")
                cnn = scores(a["predictions"], 10)
                pix = a["metrics"].mean(axis=(0, 2))
            attribute(
                name,
                206,
                kind,
                {"cnn": cnn.mean(1), "spread": pix[:, 0], "energy": pix[:, 1]},
                diffs,
                nodes,
            )
    write_csv(out / "transfer_real.csv", real)
    write_csv(out / "transfer_contrasts.csv", diffs)
    write_csv(out / "transfer_nodes.csv", nodes)
    transfer_table(out, nodes)
    print("New datasets", real)
    for r in nodes:
        if r["node"] == 1:
            print(
                r["dataset"],
                r["model"],
                r["metric"],
                "positive",
                r["positive"],
                "total",
                r["total"],
                "effects",
                [
                    round(q["shapley"], 6)
                    for q in nodes
                    if all(q[k] == r[k] for k in ("dataset", "model", "metric"))
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sprites-only", action="store_true")
    p.add_argument("--transfer", type=Path, default=RESULTS / "transfer")
    p.add_argument("--models", type=Path, default=RESULTS / "transfer")
    p.add_argument("--out", type=Path, default=RESULTS / "attribution")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sprites(args.out)
    if not args.sprites_only:
        transfer(args.out, args.transfer, args.models)
