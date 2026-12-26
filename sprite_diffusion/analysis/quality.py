"""Audit both classifiers, recompute five-step effects and summarize pixel measures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from sprite_diffusion.analysis.nodes import write_csv
from sprite_diffusion.analysis.replication import TOTAL, digest, model_rows, pair_rows
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.schedules import LABELS, MODELS, NOISE, SEEDS, N, schedule

METHODS = ("cnn", "kernel")
METRICS = ("spread", "nearest", "copies", "energy")


def analyze(root):
    config = root / "evaluation.json"
    meta = json.loads(config.read_text())
    if (
        meta["metrics"] != list(METRICS)
        or meta["seed_pairs"] != list(SEEDS[1:])
        or meta["noise"] != list(NOISE)
    ):
        raise ValueError("Unexpected analysis set")
    tables = {m: defaultdict(list) for m in METHODS}
    stats = []
    count = 0
    real = []
    for m in METHODS:
        cm = np.array(meta[f"{m}_confusion"])
        if cm.sum(1).tolist() != [18, 96, 18, 102, 24]:
            raise ValueError("Real test set counts changed")
        real.append(
            dict(
                method=m,
                hits=cm.trace(),
                n=cm.sum(),
                accuracy=100 * cm.trace() / cm.sum(),
                macro=100 * np.mean(cm.diagonal() / cm.sum(1)),
                **dict(zip(LABELS, cm.diagonal(), strict=True)),
            )
        )
    for s in SEEDS[1:]:
        rows = {m: {} for m in METHODS}
        for k in MODELS:
            name = f"{s}-{k}.npz"
            ref = RESULTS / "robust" / name
            with (
                np.load(root / name, allow_pickle=False) as data,
                np.load(ref, allow_pickle=False) as old,
            ):
                pred = {"cnn": old["predictions"], "kernel": data["predictions"]}
                x = data["metrics"]
                if not (
                    str(data["source_sha256"])
                    == digest(ref)
                    == meta["source_sha256"][name]
                    and str(data["evaluation_sha256"]) == digest(config)
                    and x.shape
                    == (len(NOISE), len(schedule(k)), len(LABELS), len(METRICS))
                    and np.isfinite(x).all()
                    and (x >= 0).all()
                    and np.allclose(x[:, :, :, 0], old["rms"], rtol=0, atol=1e-6)
                    and all(
                        a.shape == (*x.shape[:3], N)
                        and a.max() < len(LABELS)
                        and a.dtype == np.uint8
                        for a in pred.values()
                    )
                ):
                    raise ValueError(name)
            count += pred["cnn"].size
            for m in METHODS:
                rows[m][k] = model_rows(s, k, pred[m], x[:, :, :, 0], tables[m])
            for i, (path, spec) in enumerate(schedule(k).items()):
                item = {
                    "seed": s,
                    "model": k,
                    "path": path,
                    "aliases": " ".join(spec["aliases"]),
                    "n": TOTAL,
                    "disagree_pct": 100
                    * float((pred["cnn"][:, i] != pred["kernel"][:, i]).mean()),
                }
                for j, metric in enumerate(METRICS):
                    vals = x[:, i, :, j]
                    item[metric] = (
                        int(vals.sum()) if metric == "copies" else float(vals.mean())
                    )
                stats.append(item)
        for m in METHODS:
            pair_rows(s, rows[m], tables[m])
    write_csv(root / "real.csv", real)
    write_csv(root / "pixels.csv", stats)
    for tab in ("cells", "nodes", "first", "budget", "pairs"):
        write_csv(
            root / (tab + ".csv"),
            [{"method": m, **r} for m in METHODS for r in tables[m][tab]],
        )
    pooled = []

    def add(metric, tag, values):
        if len(values) != 4:
            raise ValueError(metric)
        pooled.append(
            {
                "comparison": metric,
                "evaluator": tag,
                "mean": mean(values),
                "sd": stdev(values),
                **dict(zip(map(str, SEEDS[1:]), values, strict=True)),
            }
        )

    for m in METHODS:
        t = tables[m]
        for g in ("time", "angle", "variance"):
            add(
                "gap_5_" + g,
                m,
                [r[f"abs_{g}_gap_pp"] for r in t["pairs"] if r["budget"] == 5],
            )
        for k in MODELS:
            add(
                k + "_first_node",
                m,
                [
                    r["shapley_pp"]
                    for r in t["nodes"]
                    if r["node"] == 1 and r["model"] == k
                ],
            )
            add(
                k + "_first_is_largest",
                m,
                [
                    r["largest"]
                    for r in t["nodes"]
                    if r["node"] == 1 and r["model"] == k
                ],
            )
            for b in (3, 5, 10, 20, 50):
                add(
                    k + f"_angle_minus_variance_{b}",
                    m,
                    [
                        r["delta_pp"]
                        for r in t["budget"]
                        if r["model"] == k and r["budget"] == b
                    ],
                )
        for b in (3, 5, 10, 20, 50):
            add(
                f"sensitivity_{b}",
                m,
                [r["sensitivity_pp"] for r in t["pairs"] if r["budget"] == b],
            )
        for t0, ref in [(96, 90), (96, 99), (85, 90), (85, 99)]:
            add(
                f"first_{t0}_minus_{ref}",
                m,
                [
                    r["delta_pp"]
                    for r in t["first"]
                    if r["t"] == t0 and r["reference"] == ref
                ],
            )
    for m in MODELS:
        aliases = ["angle_5", "variance_5"] + (
            ["first_90", "first_96", "first_99"] if m == "linear-variance" else []
        )
        for a in aliases:
            subset = [r for r in stats if r["model"] == m and a in r["aliases"].split()]
            for j in (*METRICS, "disagree_pct"):
                add(f"{m}_{a}", j, [r[j] for r in subset])
    write_csv(root / "summary.csv", pooled)
    # Report table. Each entry averages the four training-pair estimates.
    values = {(r["evaluator"], r["comparison"]): r["mean"] for r in pooled}
    columns = [
        "gap_5_time",
        "gap_5_angle",
        "gap_5_variance",
        "first_96_minus_90",
        "sensitivity_3",
        "sensitivity_5",
        "sensitivity_10",
        "sensitivity_20",
        "sensitivity_50",
    ]
    lines = []
    for m, label in zip(METHODS, ["CNN", "Kernel ridge"], strict=True):
        line = [label] + [f"{values[m, k]:.2f}" for k in columns]
        lines.append(" & ".join(line) + r" \\")
    (root / "comparison.tex").write_text("\n".join(lines) + "\n")
    print(
        "Scored",
        count,
        "outputs. Exact matches including flips",
        sum(r["copies"] for r in stats),
    )
    for r in pooled:
        if r["evaluator"] in METHODS and (
            "angle_minus" not in r["comparison"] or r["comparison"].endswith("_5")
        ):
            print(
                r["comparison"], r["evaluator"], round(r["mean"], 4), round(r["sd"], 4)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=RESULTS / "quality")
    analyze(p.parse_args().root)
