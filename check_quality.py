"""Independent, offline checks of the reported evaluator and image comparisons."""

import argparse
import csv
import json
from math import comb, isclose
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent / "results"
SOURCE = BASE / "robust"
SEEDS = (202, 203, 204, 205)
MODELS = ("cosine", "linear-variance")
CLASSES = ("hero", "non-hero", "food", "spell", "side-facing")


def rows(root, name):
    with (root / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def check(a, b, key):
    if not isclose(float(a), float(b), abs_tol=1e-7, rel_tol=0):
        raise ValueError(f"{key}: {a} differs from {b}")


def verify(root):
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    # Reconcile every CNN record with the original analysis.
    for table in ("cells", "nodes", "first", "budget", "pairs"):
        old = [r for r in rows(SOURCE, table) if int(r["seed"]) in SEEDS]
        current = [r for r in rows(root, table) if r.pop("method") == "cnn"]
        for a, b in zip(old, current, strict=True):
            for key, value in a.items():
                if value != b[key]:
                    check(value, b[key], (table, key))
    summary = {(r["comparison"], r["evaluator"]): r for r in rows(root, "summary")}
    cells = {
        (r["seed"], r["model"], r["path"]): r
        for r in rows(root, "cells")
        if r["method"] == "kernel"
    }
    nodes = {
        (r["seed"], r["model"], r["node"]): r
        for r in rows(root, "nodes")
        if r["method"] == "kernel"
    }
    pixels = {(r["seed"], r["model"], r["path"]): r for r in rows(root, "pixels")}
    n = copies = 0
    for seed in map(str, SEEDS):
        rates = {}
        for model in MODELS:
            name = f"{seed}-{model}.npz"
            with (
                np.load(root / name, allow_pickle=False) as data,
                np.load(SOURCE / name, allow_pickle=False) as ref,
            ):
                y = data["predictions"]
                x = data["metrics"]
                n += y.size
                for i, path in enumerate(ref["names"].tolist()):
                    key = seed, model, path
                    info = protocol["paths"][model][path]
                    counts = [np.count_nonzero(y[:, i, c, :] == c) for c in range(5)]
                    for c, hit in zip(CLASSES, counts, strict=True):
                        check(cells[key][c], hit, (key, c))
                    pct = sum(counts) / 25.6
                    check(cells[key]["rate_pct"], pct, key)
                    for a in info["aliases"]:
                        rates[model, a] = pct
                    check(
                        pixels[key]["disagree_pct"],
                        np.count_nonzero(y[:, i] != ref["predictions"][:, i]) / 25.6,
                        key,
                    )
                    for j, metric in enumerate(
                        ("spread", "nearest", "copies", "energy")
                    ):
                        values = x[:, i, :, j]
                        if metric == "copies":
                            if not np.all(
                                (values == values.astype(int))
                                & (values >= 0)
                                & (values <= 128)
                            ):
                                raise ValueError("Invalid copy count")
                            val = values.sum()
                            copies += int(val)
                        else:
                            val = values.mean()
                        check(pixels[key][metric], val, key)
                        for a in info["aliases"]:
                            if (model + "_" + a, metric) in summary:
                                check(summary[model + "_" + a, metric][seed], val, key)
            # Subset weights recompute the permutation calculation without enumerating orders.
            f = [rates[model, f"mask_{i:02d}"] for i in range(16)]
            for j in range(4):
                bit = 1 << j
                phi = sum(
                    (f[i + bit] - f[i]) / (4 * comb(3, i.bit_count()))
                    for i in range(16)
                    if not i & bit
                )
                check(
                    nodes[seed, model, str(j + 1)]["shapley_pp"], phi, (seed, model, j)
                )
                if j == 0:
                    check(
                        summary[model + "_first_node", "kernel"][seed],
                        phi,
                        (seed, model),
                    )
            t = 85 if model == "cosine" else 96
            for baseline in (90, 99):
                delta = rates[model, f"first_{t}"] - rates[model, f"first_{baseline}"]
                check(
                    summary[f"first_{t}_minus_{baseline}", "kernel"][seed],
                    delta,
                    (seed, t, baseline),
                )
        for g in ("time", "angle", "variance"):
            a, b = [rates[m, g + "_5"] for m in MODELS]
            check(summary["gap_5_" + g, "kernel"][seed], abs(a - b), (seed, g))
        for b in (3, 5, 10, 20, 50):
            delta = (
                sum(
                    abs(rates[m, f"angle_{b}"] - rates[m, f"variance_{b}"])
                    for m in MODELS
                )
                / 2
            )
            check(summary[f"sensitivity_{b}", "kernel"][seed], delta, (seed, b))
    for key, r in summary.items():
        values = [float(r[str(s)]) for s in SEEDS]
        check(r["mean"], np.mean(values), key)
        check(r["sd"], np.std(values, ddof=1), key)
    check(n, 542720, "evaluation size")
    print(
        f"Verified both evaluations for {n:,} requests and {len(summary)} summaries. Exact RGB copies: {copies}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=BASE / "quality")
    verify(parser.parse_args().root)
