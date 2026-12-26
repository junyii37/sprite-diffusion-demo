"""Render the experiment from metrics and the first samples. Requires matplotlib."""

import json
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

from sprite_diffusion.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from PIL import Image

root = RESULTS / "grid"
d = json.loads((root / "metrics.json").read_text())
ink = "#132D41"
muted = "#476174"
colors = ["#006A71", "#AE4C16"]
models = ["cosine", "linear-variance"]
names = ["Cosine", "Linear variance"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
    }
)
f = plt.figure(figsize=(12, 8.3), dpi=150)


def label(x, y, txt, size=10, col=ink, bold=False, ha="left"):
    f.text(
        x,
        y,
        txt,
        fontsize=size,
        color=col,
        weight="bold" if bold else "normal",
        ha=ha,
        va="center",
    )


label(0.044, 0.952, "Five-step DDIM grid comparison", 20, ink, True)
label(
    0.044,
    0.909,
    "Two fixed models trained with seed 201     ·     Guidance 1.5     ·     Same initial noise for all four configurations",
    11,
    muted,
)
for left, clr, name in zip([0.607, 0.757], colors, names):
    label(left, 0.95, "●  " + name, 11, clr, True)
for i, (key, title) in enumerate(
    [
        ("2026", "Original noise  ·  640 per setting"),
        ("fresh_only", "Four new batches  ·  2,560 per setting"),
    ]
):
    left = 0.086 + 0.485 * i
    label(left - 0.004, 0.846, title, 12, ink, True)
    ax = f.add_axes([left, 0.535, 0.368, 0.269])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7EA")
    ax.set_ylim(86, 96)
    ax.set_yticks(range(86, 97, 2))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlim(-0.31, 1.31)
    ax.set_xticks([0, 1], ["Equal variance", "Equal angle"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    for m, (kind, c) in enumerate(zip(models, colors)):
        r = d["paired"][kind][key]
        ys = [r[s + "_hits"] * 100 / r["n"] for s in ("variance", "angle")]
        ax.plot(
            [0, 1],
            ys,
            linestyle="-" if m == 0 else "--",
            color=c,
            lw=2.2,
            marker="o" if m == 0 else "s",
            ms=7,
            markeredgecolor="white",
        )
        for x, y in enumerate(ys):
            ax.annotate(
                f"{Decimal(str(y)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%",
                (x, y),
                xytext=(8 if x else -8, 5 - m * 10),
                textcoords="offset points",
                ha="left" if x else "right",
                va="center",
                weight="bold",
                color=c,
                fontsize=10,
            )
        ax.annotate(
            f"{r['delta_pp']:+.2f} pp",
            (0.5, sum(ys) / 2),
            xytext=(0, 21 if not m else -21),
            textcoords="offset points",
            ha="center",
            va="center",
            color=c,
            weight="bold",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
f.text(
    0.014,
    0.668,
    "Class match rate",
    ha="center",
    va="center",
    rotation=90,
    color=muted,
    weight="bold",
)
label(0.044, 0.438, "Paired samples", 12, ink, True)
label(
    0.209,
    0.438,
    "First two noise draws per class from the original batch, in the same order throughout.",
    10,
    muted,
)
left = 0.405
w = 0.55
h = w * 12 / 8.3 / 10
y0 = 0.066
for i, cl in enumerate(["Hero", "Non-hero", "Food", "Spell / item", "Side-facing"]):
    label(left + (i + 0.5) * w / 5, 0.389, cl, 10, muted, True, "center")
label(0.045, 0.389, "Model", 10, muted, True)
label(0.21, 0.389, "DDIM grid", 10, muted, True)
for row, (m, spacing) in enumerate(
    [(0, "variance"), (0, "angle"), (1, "variance"), (1, "angle")]
):
    b = y0 + (3 - row) * h
    label(0.045, b + h / 2, names[m], 10, colors[m], True)
    label(
        0.21,
        b + h / 2,
        ("Equal variance" if spacing == "variance" else "Equal angle"),
        10,
    )
    tiles = np.asarray(Image.open(root / f"{models[m]}-{spacing}.png"))
    ax = f.add_axes([left, b, w, h])
    ax.set_axis_off()
    for j in range(10):
        y = 100 * (j // 2)
        x = 100 * (j % 2)
        ax.imshow(
            tiles[y : y + 96, x : x + 96],
            extent=(j + 0.042, j + 0.958, 0.042, 0.958),
            interpolation="nearest",
        )
    ax.set(xlim=(0, 10), ylim=(0, 1))
label(
    0.044,
    0.032,
    "Matches reflect classifier predictions. The four new batches vary the initial noise only. Differences are in percentage points (pp).",
    9,
    muted,
)
f.savefig(root / "comparison.png", facecolor="white")
