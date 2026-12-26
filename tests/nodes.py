"""Check node grids, paired labels, sample sheets and Shapley values offline."""

import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from sprite_diffusion.analysis.nodes import summarize
from sprite_diffusion.paths import RESULTS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    d = RESULTS / "nodes"
    ref = RESULTS / "grid"
    grids = read(d / "grids.csv")
    effects = read(d / "effects.csv")
    raw = read(d / "predictions.csv")
    original = read(ref / "predictions.csv")
    meta = json.loads((d / "protocol.json").read_text())
    prior = json.loads((ref / "metrics.json").read_text())
    assert meta["seeds"] == [prior["report_seed"], *prior["fresh_seeds"]]
    assert meta["noise_sha256"] == prior["noise_sha256"]
    assert len(raw) == len(original) == 3200
    assert len(grids) == 192 and len(effects) == 48
    templates = {
        "linear-variance": ([80, 60, 40, 20], [90, 65, 35, 10]),
        "cosine": ([70, 56, 44, 30], [80, 60, 40, 20]),
    }
    for k, (start, end) in templates.items():
        for m, name in [(0, "variance"), (15, "angle")]:
            assert (d / f"{k}-{m:02d}.png").read_bytes() == (
                ref / f"{k}-{name}.png"
            ).read_bytes()
            for a, b in zip(raw, original, strict=True):
                assert all(
                    a[field] == b[field] for field in ["noise_seed", "index", "target"]
                )
                assert a[f"{k}_{m:02d}"] == b[k + "_" + name]
        for row in raw:
            assert all(row[f"{k}_{m:02d}"] in meta["classes"] for m in range(16))
        for batch in list(map(str, meta["seeds"])) + ["additional"]:
            rows = [g for g in grids if g["model"] == k and g["batch"] == batch]
            hits = [int(g["hits"]) for g in rows]
            n = int(rows[0]["n"])
            assert len(rows) == 16
            for m, g in enumerate(rows):
                inside = [end[i] if m & (1 << i) else start[i] for i in range(4)]
                assert list(map(int, g["nodes"].split())) == [100, *inside, 0]
                assert hits[m] - hits[0] == int(g["gained"]) - int(g["lost"])
            e = [g for g in effects if g["model"] == k and g["batch"] == batch]
            assert len(e) == 4
            # Independent subset-weighted formula, instead of 24 orderings.
            for i, t in enumerate(e):
                bit = 1 << i
                change = sum(
                    (hits[m + bit] - hits[m]) / (4 * math.comb(3, m.bit_count()))
                    for m in range(16)
                    if not m & bit
                )
                assert abs(100 * change / n - float(t["shapley_pp"])) < 1e-9
                assert (
                    abs(
                        sum(float(t[c + "_pp"]) for c in meta["classes"])
                        - float(t["shapley_pp"])
                    )
                    < 1e-9
                )
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        for file in ["protocol.json", "predictions.csv", "batches.csv"]:
            (dest / file).write_bytes((d / file).read_bytes())
        summarize(dest)
        for file in ["effects.csv", "grids.csv"]:
            assert read(d / file) == read(dest / file)
    print(
        "Verified all grids, 102,400 predictions, the experiment 1 endpoints and all attributions."
    )


if __name__ == "__main__":
    main()
