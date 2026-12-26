"""Check the paired archives and regenerate the replication tables offline."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from analyze_nodes import contributions, write_csv
from robust_design import (
    BUDGETS,
    LABELS,
    MODELS,
    NOISE,
    SEEDS,
    SELECTED,
    N,
    design,
    schedule,
)

ROOT = Path(__file__).resolve().parent / "results"
TARGET = np.arange(len(LABELS))[None, :, None]
SPELL = LABELS.index("spell")
OTHER = TARGET[0, :, 0] != SPELL
TOTAL = len(NOISE) * len(LABELS) * N


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cell(root, models, seed, model, protocol):
    path = root / f"{seed}-{model}.npz"
    directory = (
        (ROOT if model == "cosine" else ROOT / model)
        if seed == 201
        else models / str(seed) / model
    )
    train = json.loads((directory / "train.json").read_text())
    sha = digest(directory / "model.pt")
    s = train["settings"]
    last = train["history"][-1]
    if not (
        s["train_sha256"] == protocol["train_sha256"]
        and train["model_sha256"] == sha
        and s["schedule"] == model
        and s["seed"] == seed
        and s["split"] == "mirror"
        and s["steps"] == last["step"] == 12000
        and s["batch"] == 48
    ):
        raise ValueError(f"Bad training manifest for {path}")
    with np.load(path, allow_pickle=False) as z:
        data = z["predictions"]
        rms = z["rms"]
        if not (
            z["names"].tolist() == list(schedule(model))
            and z["noise_seeds"].tolist() == list(NOISE)
            and str(z["model"]) == model
            and int(z["training_seed"]) == seed
            and str(z["model_sha256"]) == sha
            and str(z["protocol_sha256"]) == digest(root / "protocol.json")
            and data.shape == (len(NOISE), len(schedule(model)), len(LABELS), N)
            and data.dtype == np.uint8
            and data.max() < len(LABELS)
            and rms.shape == data.shape[:-1]
            and np.isfinite(rms).all()
            and (rms >= 0).all()
            and (rms <= 1).all()
        ):
            raise ValueError(f"Inconsistent archive {path}")
    manifest = {
        "seed": seed,
        "model": model,
        "step": last["step"],
        "heldout_loss": last["heldout"],
        "weights_sha256": sha,
        "predictions_sha256": digest(path),
    }
    return data, rms, manifest


def score(y):
    return float(100 * (y == TARGET).mean())


def contrast(y, x):
    """All directions are y minus x with classes paired by (noise seed, index)."""
    h = y == TARGET
    ref = x == TARGET
    delta = h.astype(int) - ref
    counts = delta.sum(axis=(0, 2))
    return {
        "delta_pp": 100 * int(delta.sum()) / TOTAL,
        "gained": int((h & ~ref).sum()),
        "lost": int((ref & ~h).sum()),
        "changed_label_pct": float(100 * (y != x).mean()),
        "nonspell_pp": float(100 * delta[:, OTHER].mean()),
        **{c + "_net": int(n) for c, n in zip(LABELS, counts, strict=True)},
    }


def model_rows(seed, model, data, rms, tables):
    key = {"seed": seed, "model": model}
    aliases = {}
    for i, (name, spec) in enumerate(schedule(model).items()):
        pred = data[:, i]
        for label in spec["aliases"]:
            aliases[label] = pred
        correct = pred == TARGET
        counts = correct.sum(axis=(0, 2))
        tables["cells"].append(
            {
                **key,
                "path": name,
                "aliases": " ".join(spec["aliases"]),
                "grid": " ".join(map(str, spec["grid"])),
                "steps": len(spec["grid"]) - 1,
                "hits": int(correct.sum()),
                "n": correct.size,
                "rate_pct": score(pred),
                "nonspell_pct": float(100 * correct[:, OTHER].mean()),
                "mean_rms": float(rms[:, i].mean()),
                **dict(zip(LABELS, counts.tolist(), strict=True)),
            }
        )
    masks = [aliases[f"mask_{i:02d}"] for i in range(16)]
    rates = [score(p) for p in masks]
    alloc = contributions(rates)
    for i, value in enumerate(alloc):
        bit = 1 << i
        margins = [rates[m + bit] - rates[m] for m in range(16) if not m & bit]
        tables["nodes"].append(
            {
                **key,
                "node": i + 1,
                "shapley_pp": value,
                "min_pp": min(margins),
                "max_pp": max(margins),
                "single_pp": margins[0],
                "total_pp": rates[15] - rates[0],
                "largest": int(value == max(alloc)),
            }
        )
    chosen = SELECTED[model]
    for t, ref in [(chosen, 80), (chosen, 90), (chosen, 99), (90, 80), (99, 90)]:
        y, x = aliases[f"first_{t}"], aliases[f"first_{ref}"]
        tables["first"].append(
            {
                **key,
                "t": t,
                "reference": ref,
                "rate_pct": score(y),
                "reference_pct": score(x),
                **contrast(y, x),
            }
        )
    rows = {}
    for b in BUDGETS:
        rates = {
            s + "_pct": score(aliases[f"{s}_{b}"])
            for s in ("time", "angle", "variance")
        }
        delta = contrast(aliases[f"angle_{b}"], aliases[f"variance_{b}"])
        item = {**key, "budget": b, **rates, **delta, "abs_pp": abs(delta["delta_pp"])}
        tables["budget"].append(item)
        rows[b] = item
    return rows


def pair_rows(seed, both, tables):
    for b in BUDGETS:
        c, l = (both[m][b] for m in MODELS)
        gaps = {
            s + "_gap_pp": c[s + "_pct"] - l[s + "_pct"]
            for s in ("time", "angle", "variance")
        }
        tables["pairs"].append(
            {
                "seed": seed,
                "budget": b,
                **gaps,
                **{"abs_" + k: abs(v) for k, v in gaps.items()},
                "sensitivity_pp": (c["abs_pp"] + l["abs_pp"]) / 2,
                "changed_label_pct": (c["changed_label_pct"] + l["changed_label_pct"])
                / 2,
                "nonspell_sensitivity_pp": (
                    abs(c["nonspell_pp"]) + abs(l["nonspell_pp"])
                )
                / 2,
            }
        )


def aggregate(tables):
    """Preserve per-pair variation. No pooling across different model seeds."""
    groups = {
        "pairs": ("budget",),
        "budget": ("model", "budget"),
        "nodes": ("model", "node"),
        "first": ("model", "t", "reference"),
    }
    result = []
    for table, keys in groups.items():
        bykey = defaultdict(dict)
        for r in tables[table]:
            bykey[tuple(r[k] for k in keys)][r["seed"]] = r
        for group, obs in bykey.items():
            if set(obs) != set(SEEDS):
                raise ValueError("Missing training seed")
            for metric in obs[201]:
                if metric in keys or metric == "seed":
                    continue
                for label, seeds in [("new", SEEDS[1:]), ("all", SEEDS)]:
                    vals = [obs[s][metric] for s in seeds]
                    r = {
                        "table": table,
                        "model": "paired",
                        "budget": 5,
                        "node": "",
                        "t": "",
                        "reference": "",
                    }
                    r.update(zip(keys, group, strict=True))
                    result.append(
                        {
                            **r,
                            "metric": metric,
                            "set": label,
                            "n_seeds": len(vals),
                            "mean": mean(vals),
                            "sd": stdev(vals),
                            "min": min(vals),
                            "max": max(vals),
                        }
                    )
    return result


def analyze(root, models):
    protocol = json.loads((root / "protocol.json").read_text())
    prior = json.loads((ROOT / "first-time" / "protocol.json").read_text())
    if (
        any(protocol[k] != v for k, v in design().items())
        or prior["train_sha256"] != protocol["train_sha256"]
        or prior["probe_hits"] != protocol["probe_hits"]
        or len(set(protocol["noise_sha256"])) != len(NOISE)
        or set(protocol["noise_sha256"]) & set(prior["noise_sha256"].values())
    ):
        raise ValueError("Protocol mismatch")
    tables = defaultdict(list)
    for seed in SEEDS:
        both = {}
        for model in MODELS:
            data, rms, manifest = load_cell(root, models, seed, model, protocol)
            tables["checkpoints"].append(manifest)
            both[model] = model_rows(seed, model, data, rms, tables)
        pair_rows(seed, both, tables)
    if len({r["weights_sha256"] for r in tables["checkpoints"]}) != len(SEEDS) * len(
        MODELS
    ):
        raise ValueError("Duplicate checkpoint")
    tables["summary"] = aggregate(tables)
    for name, rows in tables.items():
        write_csv(root / (name + ".csv"), rows)
    print(
        "Recounted",
        sum(r["n"] for r in tables["cells"]),
        "predictions on",
        len(tables["checkpoints"]),
        "checkpoints.",
    )
    for r in tables["summary"]:
        if (
            r["set"] == "new"
            and r["table"] == "pairs"
            and r["metric"]
            in (
                "abs_time_gap_pp",
                "abs_angle_gap_pp",
                "abs_variance_gap_pp",
                "sensitivity_pp",
                "changed_label_pct",
            )
        ):
            print(
                r["budget"], r["metric"], round(r["mean"], 3), "+/-", round(r["sd"], 3)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT / "robust")
    p.add_argument("--models", type=Path, default=ROOT / "robust" / "models")
    args = p.parse_args()
    analyze(args.root, args.models)
