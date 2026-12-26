"""Score each grid and decompose the angle-minus-variance gap in 24 orders."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean

from sprite_diffusion.paths import RESULTS


def contributions(scores):
    """Exact Shapley contributions for the four binary switches."""
    effects = [[] for _ in range(4)]
    for order in itertools.permutations(range(4)):
        mask = 0
        for i in order:
            nxt = mask | (1 << i)
            effects[i].append(scores[nxt] - scores[mask])
            mask = nxt
    values = list(map(mean, effects))
    if not math.isclose(sum(values), scores[-1] - scores[0], abs_tol=1e-9):
        raise ValueError("Attribution mismatch")
    return values


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(folder):
    meta = json.loads((folder / "protocol.json").read_text())
    with (folder / "batches.csv").open() as f:
        batches = list(csv.DictReader(f))
    with (folder / "predictions.csv").open() as f:
        raw = list(csv.DictReader(f))
    by_key = {(r["model"], int(r["mask"]), int(r["seed"])): r for r in batches}
    seeds = meta["seeds"]
    models = meta["model_sha256"]
    labels = meta["classes"]
    keys = {(int(r["noise_seed"]), int(r["index"]), r["target"]) for r in raw}
    expected = set(itertools.product(seeds, range(meta["n_per_class"]), labels))
    if keys != expected or len(raw) != len(expected):
        raise ValueError("Missing or duplicated paired observations")
    if len(by_key) != len(batches) or len(by_key) != len(models) * 16 * len(seeds):
        raise ValueError("Wrong grid count")
    blocks = {str(s): [s] for s in seeds}
    blocks["additional"] = seeds[1:]
    grids = []
    effects = []
    for kind in models:
        paths = [
            list(map(int, by_key[kind, m, seeds[0]]["nodes"].split()))
            for m in range(16)
        ]
        for block, subset in blocks.items():
            paired = [r for r in raw if int(r["noise_seed"]) in subset]
            n = len(paired)
            correct = [
                [r[f"{kind}_{m:02d}"] == r["target"] for r in paired] for m in range(16)
            ]
            counts = list(map(sum, correct))
            by_class = {
                c: [
                    sum(
                        c == r["target"] and hit
                        for hit, r in zip(row, paired, strict=True)
                    )
                    for row in correct
                ]
                for c in labels
            }
            for m in range(16):
                rows = [by_key[kind, m, s] for s in subset]
                if counts[m] != sum(int(r["hits"]) for r in rows) or any(
                    by_class[c][m] != sum(int(r[c]) for r in rows) for c in labels
                ):
                    raise ValueError("CSV counts disagree")
                gained = sum(
                    a and not b for a, b in zip(correct[m], correct[0], strict=True)
                )
                grids.append(
                    {
                        "model": kind,
                        "batch": block,
                        "mask": m,
                        "nodes": " ".join(map(str, paths[m])),
                        "n": n,
                        "hits": counts[m],
                        "gained": gained,
                        "lost": gained - counts[m] + counts[0],
                        "delta_pp": 100 * (counts[m] - counts[0]) / n,
                        "mean_batch_rms": mean(
                            float(r["within_class_rms"]) for r in rows
                        ),
                        **{c: by_class[c][m] for c in labels},
                    }
                )
            alloc = contributions(counts)
            class_alloc = {c: contributions(by_class[c]) for c in labels}
            for i, bit in enumerate([1, 2, 4, 8]):
                margins = [
                    counts[m + bit] - counts[m] for m in range(16) if not m & bit
                ]
                effects.append(
                    {
                        "model": kind,
                        "batch": block,
                        "node": i + 1,
                        "from": paths[0][i + 1],
                        "to": paths[-1][i + 1],
                        "n": n,
                        "single_pp": 100 * (counts[bit] - counts[0]) / n,
                        "last_pp": 100 * (counts[15] - counts[15 - bit]) / n,
                        "min_pp": 100 * min(margins) / n,
                        "max_pp": 100 * max(margins) / n,
                        "shapley_pp": 100 * alloc[i] / n,
                        **{c + "_pp": 100 * class_alloc[c][i] / n for c in labels},
                    }
                )
            print(kind, block, counts, "pp", [round(100 * x / n, 3) for x in alloc])
    write_csv(folder / "grids.csv", grids)
    write_csv(folder / "effects.csv", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=RESULTS / "nodes")
    summarize(p.parse_args().folder)
