"""Plot the integer sweep and paired confirmation comparisons (matplotlib)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

from sprite_diffusion.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#142E42"
MUTED = "#475F71"
GRID = "#DCE5E9"
STYLE = {
    "linear-variance": ("Linear variance", "#AB4914", "o"),
    "cosine": ("Cosine", "#006D72", "s"),
}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def contrast(rows, k, t, ref):
    if t == ref:
        return 0, 0, 0
    r = next(
        r
        for r in rows
        if r["model"] == k and {int(r["t"]), int(r["reference"])} == {t, ref}
    )
    d, l, h = (float(r[i]) for i in ["delta_pp", "lo95_pp", "hi95_pp"])
    return (d, l, h) if t > ref else (-d, -h, -l)


def examples(root, meta):
    """Render unfiltered spell/item requests from the first confirmation batch."""
    import hashlib

    import torch

    from sprite_diffusion.experiments.grids import MODELS, draw
    from sprite_diffusion.experiments.nodes import noise
    from sprite_diffusion.sample import load

    torch.set_num_threads(1)
    kind = "linear-variance"
    seed = meta["confirmation"][0]
    path = MODELS[kind] / "model.pt"
    z = noise(seed)
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != meta["model_sha256"][kind]
        or hashlib.sha256(z.numpy().tobytes()).hexdigest()
        != meta["noise_sha256"][str(seed)]
    ):
        raise ValueError("Model or noise differs from confirmation run")
    net = load(path)
    target = "spell"
    c = meta["classes"].index(target)
    labels = {
        int(r["index"]): r
        for r in read(root / "confirmation_predictions.csv")
        if r["model"] == kind and int(r["seed"]) == seed and r["target"] == target
    }
    times = sorted(set(meta["confirmation_fixed"]) | {meta["selected"][kind]})
    w, h, dpi = 1440, 212 + 154 * len(times), 144
    f = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)

    def put(x, y, s, size=10, color=INK, weight="normal", ha="left"):
        f.text(
            x / w,
            1 - y / h,
            s,
            fontsize=size,
            color=color,
            ha=ha,
            va="center",
            weight=weight,
        )

    for col in range(10):
        put(224 + col * 126, 154, f"#{col}", 12, MUTED, ha="center")
    for j, t in enumerate(times):
        key = f"t{t}" if t in meta["confirmation_fixed"] else "selected"
        samples = draw(net, z[:32], [100, t, 60, 40, 20, 0])[c]
        rgb = ((samples + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        y = 181 + 154 * j
        put(52, y + 48, f"t = {t}", 13, INK, "bold")
        for col in range(10):
            x = 224 + col * 126
            ax = f.add_axes([(x - 48) / w, 1 - (y + 96) / h, 96 / w, 96 / h])
            ax.imshow(rgb[col], interpolation="nearest")
            ax.set_axis_off()
            label = labels[col][key]
            hit = label == target
            put(
                x,
                y + 116,
                "match" if hit else label,
                11,
                "#006D72" if hit else "#AB4914",
                "bold" if hit else "normal",
                "center",
            )
    f.savefig(
        root / "spells.png", facecolor="white", bbox_inches="tight", pad_inches=0.1
    )
    plt.close(f)


def main(root):
    meta = json.loads((root / "protocol.json").read_text())
    curves = read(root / "curve.csv")
    pairs = read(root / "paired.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": MUTED,
        }
    )
    f = plt.figure(figsize=(12.8, 6.25), dpi=160)

    def label(x, y, txt, sz=10, color=INK, bold=False, ha="left"):
        f.text(
            x,
            y,
            txt,
            fontsize=sz,
            color=color,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    label(0.023, 0.818, "A    CNN match rate by first timestep", 15, INK, True)
    label(0.565, 0.818, "B    Selected timestep vs. alternatives", 15, INK, True)
    ax = f.add_axes([0.08, 0.225, 0.415, 0.432])
    bx = f.add_axes([0.693, 0.225, 0.26, 0.49])
    for a, axis in [(ax, "y"), (bx, "x")]:
        a.set_axisbelow(True)
        a.grid(axis=axis, lw=0.85, color=GRID)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
    ticks = []
    positions = []
    lo, hi = 0, 0
    for idx, (k, (name, c, marker)) in enumerate(STYLE.items()):
        peak = meta["selected"][k]
        values = {
            int(r["t"]): float(r["rate_pct"])
            for r in curves
            if r["model"] == k and r["stage"] == "scan"
        }
        ax.plot(
            list(values),
            list(values.values()),
            color=c,
            lw=2,
            ms=4,
            marker=marker,
            markeredgewidth=0.4,
            markeredgecolor="white",
        )
        ax.scatter(
            peak,
            values[peak],
            color=c,
            s=78,
            marker=marker,
            edgecolor="white",
            lw=1.2,
            zorder=6,
        )
        ax.annotate(
            f"t = {peak}",
            xy=(peak, values[peak]),
            xytext=((10, 18) if idx == 0 else (-12, 17)),
            textcoords="offset points",
            va="center",
            ha="center",
            fontsize=12,
            color=c,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": c, "shrinkB": 6},
        )
        label(
            0.051 + idx * 0.176,
            0.729,
            "●  " + name if not idx else "■  " + name,
            12,
            c,
            True,
        )
        for n, ref in enumerate([80, 90, 99]):
            y = 6 - idx * 3.6 - n
            d, low, high = contrast(pairs, k, peak, ref)
            lo = min(lo, low)
            hi = max(hi, high)
            bx.errorbar(
                d,
                y,
                xerr=[[d - low], [high - d]],
                color=c,
                fmt=marker,
                markersize=6,
                elinewidth=1.7,
                capsize=3,
                zorder=6,
            )
            positions.append(y)
            ticks.append(f"{peak} vs. {ref}")
            bx.annotate(
                f"{d:+.2f}",
                (high, y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                weight="bold",
                color=c,
            )
    ax.set(
        xlim=(60.3, 99.7),
        ylim=(75, 97.5),
        xticks=[61, 65, 70, 75, 80, 85, 90, 95, 99],
        yticks=[75, 80, 85, 90, 95],
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("First interior time t", labelpad=10)
    bx.set(
        ylim=(-0.35, 6.75),
        yticks=positions,
        yticklabels=ticks,
        xlim=(lo - 0.5, hi + 2.25),
    )
    bx.axvline(0, lw=1.3, color="#738798")
    bx.axhline(3.2, color=GRID, lw=0.85)
    for tick, kind in zip(
        bx.get_yticklabels(), list(STYLE)[:1] * 3 + list(STYLE)[1:] * 3, strict=True
    ):
        tick.set_color(STYLE[kind][1])
    bx.set_xlabel("Change in match rate (pp)", labelpad=10)
    f.savefig(
        root / "sweep.png", facecolor="white", bbox_inches="tight", pad_inches=0.07
    )
    plt.close(f)
    examples(root, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=RESULTS / "first-time")
    main(p.parse_args().root)
