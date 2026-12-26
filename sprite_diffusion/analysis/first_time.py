"""Rescore the full fixed-tail sweep and bootstrap paired differences on new noise."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from sprite_diffusion.analysis.nodes import write_csv
from sprite_diffusion.paths import RESULTS


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def noise_angle(kind, t):
    """Degrees, with zero denoting clean data and 90 denoting pure noise."""
    if kind == "linear-variance":
        return math.degrees(math.asin(math.sqrt(t / 100)))
    if kind == "cosine":
        return 0.9 * t
    raise ValueError(kind)


def bootstrap(delta):
    """Each draw supplies five labels. Resample noise vectors, keeping their labels together."""
    by_noise = delta.mean(axis=1)
    rng = np.random.default_rng(62813)
    samples = []
    for _ in range(100):
        ids = rng.integers(len(by_noise), size=(200, len(by_noise)))
        samples.extend(by_noise[ids].mean(1) * 100)
    return np.percentile(samples, [2.5, 97.5]).tolist()


def analyze(root, archive):
    meta = json.loads((root / "protocol.json").read_text())
    report = [meta["report"]]
    scan = meta["scan"]
    test = meta["confirmation"]
    batches = read(root / "batches.csv")
    classes = meta["classes"]
    n = meta["n_per_class"]
    seen = report + scan + test
    if (
        len(set(seen)) != len(seen)
        or len(set(meta["noise_sha256"].values())) != len(seen)
        or meta["grid"] != [100, "t", 60, 40, 20, 0]
        or meta["times"] != list(range(61, 100))
    ):
        raise ValueError("Invalid sweep protocol")
    anchors = {
        ("linear-variance", 80): 0,
        ("linear-variance", 90): 1,
        ("cosine", 70): 14,
        ("cosine", 80): 15,
    }
    prior = {
        (int(r["noise_seed"]), int(r["index"]), r["target"]): r
        for r in read(archive / "predictions.csv")
    }
    old = json.loads((archive / "protocol.json").read_text())
    for key in [
        "split",
        "model_sha256",
        "train_sha256",
        "cfg",
        "n_per_class",
        "training_seed",
        "probe_seed",
        "classes",
    ]:
        if meta[key] != old[key]:
            raise ValueError(f"Experiment 2 differs in {key}")
    if old["noise_sha256"] != [meta["noise_sha256"][str(s)] for s in report + scan]:
        raise ValueError("Mismatched initial noise")
    counts = {(r["model"], int(r["seed"]), int(r["t"])): r for r in batches}
    used = set()
    summary = []
    comparisons = []
    for phase, seeds in [("scan", report + scan), ("confirmation", test)]:
        raw = read(root / f"{phase}_predictions.csv")
        predictions = {
            (r["model"], int(r["seed"]), int(r["index"]), r["target"]): r for r in raw
        }
        keys = set(itertools.product(meta["model_sha256"], seeds, range(n), classes))
        if len(raw) != len(predictions) or set(predictions) != keys:
            raise ValueError("Incomplete predictions")
        for k, chosen in meta["selected"].items():
            cols = {
                t: f"t{t}"
                for t in meta["times"]
                if phase == "scan" or t in meta["confirmation_fixed"]
            }
            if phase == "confirmation":
                if chosen in cols and any(
                    r["selected"] != r[cols[chosen]] for r in raw if r["model"] == k
                ):
                    raise ValueError("Inconsistent repeated confirmation column")
                cols.setdefault(chosen, "selected")
            correct = {}
            for t, col in cols.items():
                by_seed = []
                for s in seeds:
                    obs = [
                        [predictions[k, s, i, c][col] for c in classes]
                        for i in range(n)
                    ]
                    if any(val not in classes for row in obs for val in row):
                        raise ValueError("Unknown prediction")
                    if phase == "scan" and (k, t) in anchors:
                        prior_column = f"{k}_{anchors[k, t]:02d}"
                        if any(
                            obs[i][j] != prior[s, i, c][prior_column]
                            for i in range(n)
                            for j, c in enumerate(classes)
                        ):
                            raise ValueError("Experiment 2 prediction mismatch")
                    hits = np.asarray(obs) == np.array(classes)
                    check = counts[k, s, t]
                    used.add((k, s, t))
                    if (
                        hits.sum() != int(check["hits"])
                        or hits.size != int(check["n"])
                        or hits.sum(0).tolist() != [int(check[c]) for c in classes]
                    ):
                        raise ValueError((k, s, t, "Count mismatch"))
                    by_seed.append(hits)
                correct[t] = np.stack(by_seed)
            parts = (
                [("report", report, slice(0, 1)), ("scan", scan, slice(1, None))]
                if phase == "scan"
                else [("confirmation", test, slice(None))]
            )
            for name, subset, idx in parts:
                results = {}
                for t, arr in correct.items():
                    h = arr[idx]
                    ref = correct[80][idx]
                    results[t] = int(h.sum())
                    other = h[:, :, [c != "spell" for c in classes]]
                    summary.append(
                        {
                            "model": k,
                            "stage": name,
                            "t": t,
                            "first_jump": 100 - t,
                            "second_jump": t - 60,
                            "first_angle_deg": 90 - noise_angle(k, t),
                            "second_angle_deg": noise_angle(k, t) - noise_angle(k, 60),
                            "n": h.size,
                            "hits": results[t],
                            "rate_pct": 100 * h.mean(),
                            "gained_vs_80": int((h & ~ref).sum()),
                            "lost_vs_80": int((~h & ref).sum()),
                            "nonspell_pct": 100 * other.mean(),
                            "batch_mean_rms": mean(
                                float(counts[k, s, t]["within_class_rms"])
                                for s in subset
                            ),
                            **dict(zip(classes, h.sum((0, 1)).tolist(), strict=True)),
                        }
                    )
                if name == "scan":
                    best = sorted(
                        t for t in results if results[t] == max(results.values())
                    )
                    if best != meta["all_maximizers"][k] or best[0] != chosen:
                        raise ValueError("Locked selection not recovered from scan")
                    print(k, "scan leaders", best, "hits", max(results.values()))
                if name == "confirmation":
                    for ref_t, t in itertools.combinations(sorted(cols), 2):
                        x, y = correct[ref_t], correct[t]
                        delta = y.astype(int) - x
                        lo, hi = bootstrap(delta.reshape(-1, len(classes)))
                        comparisons.append(
                            {
                                "model": k,
                                "t": t,
                                "reference": ref_t,
                                "n": x.size,
                                "gained": int((y & ~x).sum()),
                                "lost": int((x & ~y).sum()),
                                "delta_pp": 100 * delta.mean(),
                                "lo95_pp": lo,
                                "hi95_pp": hi,
                                "positive_batches": int((delta.sum((1, 2)) > 0).sum()),
                                "tied_batches": int((delta.sum((1, 2)) == 0).sum()),
                                **dict(
                                    zip(
                                        classes, delta.sum((0, 1)).tolist(), strict=True
                                    )
                                ),
                            }
                        )
    if used != set(counts) or len(counts) != len(batches):
        raise ValueError("Extra or duplicate batches")
    write_csv(root / "curve.csv", summary)
    write_csv(root / "paired.csv", comparisons)
    print(
        "Recounted", len(batches) * n * len(classes), "outputs and matched all anchors."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=RESULTS / "first-time")
    parser.add_argument("--archive", type=Path, default=RESULTS / "nodes")
    args = parser.parse_args()
    analyze(args.root, args.archive)
