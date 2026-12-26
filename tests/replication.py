"""Audit the CSVs directly from the prediction archives, without Torch or inference."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np

from sprite_diffusion.paths import RESULTS


def close(a, b):
    if not math.isclose(float(a), float(b), abs_tol=1e-10):
        raise ValueError(f"{a} differs from {b}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def grid_check(model, steps, method, actual):
    """Independent O(steps * horizon) cost check via cumulative minima."""
    q = np.linspace(0, 1, steps + 1)
    if method == "angle" and model == "linear-variance":
        q = np.sin(q * np.pi / 2) ** 2
    if method == "variance" and model == "cosine":
        q = np.arccos(1 - 2 * q) / np.pi
    ideal = q * 100
    require(
        len(actual) == steps + 1
        and actual[0] == 100
        and actual[-1] == 0
        and all(a > b for a, b in itertools.pairwise(actual)),
        "Invalid path",
    )
    cost = np.full(101, np.inf)
    cost[0] = 0
    ticks = np.arange(101)
    for x in ideal[1:]:
        cost = np.r_[np.inf, np.minimum.accumulate(cost[:-1])] + (ticks - x) ** 2
    close(cost[-1], np.sum((np.asarray(actual[::-1]) - ideal) ** 2))


def audit(root):
    def table(name):
        with (root / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    protocol = json.loads((root / "protocol.json").read_text())
    cells = table("cells")
    accounts = table("checkpoints")
    tables = {k: table(k) for k in ("nodes", "budget", "pairs", "first")}

    def one(collection, **keys):
        found = [
            row for row in collection if all(row[k] == str(v) for k, v in keys.items())
        ]
        if len(found) != 1:
            raise ValueError(keys)
        return found[0]

    require(
        [len(cells), len(accounts), *(len(t) for t in tables.values())]
        == [265, 10, 40, 50, 25, 50],
        "Incomplete tables",
    )
    count = 0
    for seed in range(201, 206):
        paired = {}
        for kind in ["cosine", "linear-variance"]:
            key = {"seed": seed, "model": kind}
            manifest = one(accounts, **key)
            path = root / f"{seed}-{kind}.npz"
            require(
                hashlib.sha256(path.read_bytes()).hexdigest()
                == manifest["predictions_sha256"],
                "Artifact digest failed",
            )
            with np.load(path, allow_pickle=False) as archive:
                names = archive["names"].tolist()
                data = archive["predictions"]
                require(
                    manifest["weights_sha256"] == str(archive["model_sha256"]),
                    "Weights mismatch",
                )
                require(
                    archive["noise_seeds"].tolist() == [920100, 920101, 920102, 920103],
                    "Unpaired noise",
                )
                require(data.shape == (4, len(names), 5, 128), "Array shape mismatch")
                count += data.size
                preds = {}
                rates = {}
                nodes = {}
                expected = np.broadcast_to(
                    np.arange(5)[None, :, None], (4, 5, 128)
                ).ravel()
                for idx, name in enumerate(names):
                    spec = protocol["paths"][kind][name]
                    row = one(cells, **key, path=name)
                    y = data[:, idx].ravel()
                    counts = np.bincount(expected[y == expected], minlength=5)
                    require(
                        [int(row[c]) for c in protocol["classes"]] == counts.tolist(),
                        "Class count mismatch",
                    )
                    close(row["rate_pct"], 100 * sum(counts) / len(y))
                    close(
                        row["mean_rms"], statistics.mean(archive["rms"][:, idx].ravel())
                    )
                    require(
                        row["grid"] == " ".join(map(str, spec["grid"])), "Grid mismatch"
                    )
                    for a in spec["aliases"]:
                        preds[a] = y
                        rates[a] = float(row["rate_pct"])
                        nodes[a] = spec["grid"]
            for b in (3, 5, 10, 20, 50):
                budget = one(tables["budget"], **key, budget=b)
                for spacing in ("time", "angle", "variance"):
                    k = f"{spacing}_{b}"
                    grid_check(kind, b, spacing, nodes[k])
                    close(budget[spacing + "_pct"], rates[k])
                a, v = preds[f"angle_{b}"], preds[f"variance_{b}"]
                close(
                    budget["delta_pp"],
                    100 * int((a == expected).sum() - (v == expected).sum()) / len(a),
                )
                close(
                    budget["changed_label_pct"], 100 * np.count_nonzero(a != v) / len(a)
                )
                paired[kind, b] = budget
            rates16 = [rates[f"mask_{m:02d}"] for m in range(16)]
            for m in range(16):
                expected_path = (
                    [100]
                    + [
                        nodes["angle_5" if m & (1 << i) else "variance_5"][i + 1]
                        for i in range(4)
                    ]
                    + [0]
                )
                require(expected_path == nodes[f"mask_{m:02d}"], "Invalid switch")
            for i in range(4):
                effect = sum(
                    (rates16[m | (1 << i)] - rates16[m])
                    / (4 * math.comb(3, m.bit_count()))
                    for m in range(16)
                    if not m & (1 << i)
                )
                close(one(tables["nodes"], **key, node=i + 1)["shapley_pp"], effect)
            for row in tables["first"]:
                if row["model"] != kind or int(row["seed"]) != seed:
                    continue
                t, ref = int(row["t"]), int(row["reference"])
                for pt in [t, ref]:
                    require(
                        nodes[f"first_{pt}"] == [100, pt, 60, 40, 20, 0], "Tail changed"
                    )
                hit = preds[f"first_{t}"] == expected
                base = preds[f"first_{ref}"] == expected
                close(row["gained"], np.count_nonzero(hit & ~base))
                close(row["lost"], np.count_nonzero(base & ~hit))
                close(
                    row["delta_pp"],
                    100 * (int(row["gained"]) - int(row["lost"])) / len(hit),
                )
                other = expected != 3
                close(
                    row["nonspell_pp"], 100 * (hit[other].mean() - base[other].mean())
                )
        for b in (3, 5, 10, 20, 50):
            pair = one(tables["pairs"], seed=seed, budget=b)
            c, l = paired["cosine", b], paired["linear-variance", b]
            for spacing in ("time", "angle", "variance"):
                difference = float(c[spacing + "_pct"]) - float(l[spacing + "_pct"])
                close(pair[spacing + "_gap_pp"], difference)
                close(pair["abs_" + spacing + "_gap_pp"], abs(difference))
            close(
                pair["sensitivity_pp"],
                0.5 * (abs(float(c["delta_pp"])) + abs(float(l["delta_pp"]))),
            )
    for item in table("summary"):
        rows = tables[item["table"]]
        matched = [
            float(row[item["metric"]])
            for row in rows
            if all(
                row[k] == item[k]
                for k in ("model", "budget", "node", "t", "reference")
                if k in row
            )
            and (item["set"] == "all" or row["seed"] != "201")
        ]
        require(len(matched) == int(item["n_seeds"]), "Wrong replication count")
        close(item["mean"], np.mean(matched))
        close(item["sd"], np.std(matched, ddof=1))
    require(count == 678400, "Incomplete prediction set")
    print(
        f"Verified {count:,} predictions, grids, subset-weight effects, paired changes and sample SDs."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=RESULTS / "robust")
    audit(p.parse_args().root)
