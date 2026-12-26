"""Plot the integer sweep and paired confirmation comparisons (matplotlib)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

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

    from experiment1 import MODELS, draw
    from experiment2 import noise
    from sample import load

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

    put(
        52,
        48,
        "Spell and item requests on the linear variance model",
        16,
        weight="bold",
    )
    put(
        52,
        96,
        f"Each column starts from the same noise across rows. These are the first ten draws from confirmation seed {seed}.",
        10,
        MUTED,
    )
    for col in range(10):
        put(224 + col * 126, 154, f"#{col}", 10, MUTED, ha="center")
    for j, t in enumerate(times):
        key = f"t{t}" if t in meta["confirmation_fixed"] else "selected"
        samples = draw(net, z[:32], [100, t, 60, 40, 20, 0])[c]
        rgb = ((samples + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        y = 181 + 154 * j
        put(52, y + 48, f"t = {t}", 11, INK, "bold")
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
                9,
                "#006D72" if hit else "#AB4914",
                "bold" if hit else "normal",
                "center",
            )
    put(
        52,
        h - 28,
        "Labels show whether the CNN matched the request. For a miss, the label gives the predicted class.",
        9.5,
        MUTED,
    )
    f.savefig(root / "spells.png", facecolor="white")
    plt.close(f)


def main(root):
    meta = json.loads((root / "protocol.json").read_text())
    curves = read(root / "curve.csv")
    pairs = read(root / "paired.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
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

    label(
        0.039,
        0.927,
        "Five-step DDIM   /   How short should the first jump be?",
        18,
        INK,
        True,
    )
    label(
        0.039,
        0.862,
        "100  →  t  →  60  →  40  →  20  →  0      •      Larger t means a shorter first jump and a longer second jump.",
        11,
        MUTED,
    )
    label(0.039, 0.77, "A    All 39 choices for t", 13, INK, True)
    label(0.575, 0.77, "B    Selected time vs. fixed alternatives", 13, INK, True)
    label(0.039, 0.719, "CNN match rate on 2,560 sprites per setting", 10, MUTED)
    label(
        0.575, 0.719, "Paired differences on 5,120 new sprites per setting", 10, MUTED
    )
    ax = f.add_axes([0.084, 0.225, 0.44, 0.432])
    bx = f.add_axes([0.70, 0.225, 0.255, 0.432])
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
            fontsize=10,
            color=c,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": c, "shrinkB": 6},
        )
        label(
            0.081 + idx * 0.143,
            0.664,
            "●  " + name if not idx else "■  " + name,
            10,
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
        xlim=(lo - 0.5, hi + 1.6),
    )
    bx.axvline(0, lw=1.3, color="#738798")
    bx.axhline(3.2, color=GRID, lw=0.85)
    for tick, kind in zip(
        bx.get_yticklabels(), list(STYLE)[:1] * 3 + list(STYLE)[1:] * 3, strict=True
    ):
        tick.set_color(STYLE[kind][1])
    bx.set_xlabel("Change in match rate (percentage points)", labelpad=10)
    label(
        0.039,
        0.076,
        "The lower time wins each tie in A (96 and 97 for linear variance, 85 and 87 for cosine). Panel B uses eight new noise batches.",
        9.5,
        MUTED,
    )
    label(
        0.039,
        0.038,
        "Paired 95% bootstrap intervals describe sampling noise with fixed model weights, classifier and guidance scale 1.5.",
        9.5,
        MUTED,
    )
    f.savefig(root / "sweep.png", facecolor="white")
    plt.close(f)
    examples(root, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("results/first-time"))
    main(p.parse_args().root)
