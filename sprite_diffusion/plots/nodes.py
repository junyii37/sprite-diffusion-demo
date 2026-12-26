"""Plot pooled results on the four additional noise batches. Requires matplotlib."""

import csv

import matplotlib

from sprite_diffusion.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = RESULTS / "nodes"


def read(filename, kind):
    with (ROOT / filename).open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["batch"] == "additional" and r["model"] == kind
        ]


def main():
    ink = "#172E44"
    muted = "#4D6678"
    rule = "#DCE5E9"
    orange = "#B14B16"
    teal = "#006D71"
    gray = "#748797"
    linear = "linear-variance"
    plt.rcParams.update(
        {"font.size": 10, "text.color": ink, "xtick.color": muted, "ytick.color": ink}
    )
    fig = plt.figure(figsize=(12, 5.9), dpi=160)

    def label(x, y, t, size=10, fg=ink, b=False):
        fig.text(
            x,
            y,
            t,
            fontsize=size,
            color=fg,
            weight="bold" if b else "normal",
            va="center",
        )

    label(
        0.04,
        0.922,
        "Five-step DDIM   /   The first interior time matters most",
        19,
        ink,
        True,
    )
    label(
        0.04,
        0.855,
        "All 16 grids per model    ·    2,560 outputs per grid    ·    Four shared noise batches    ·    Fixed weights and guidance (1.5)",
        10.5,
        muted,
    )
    label(0.04, 0.751, "A    Switching only the first node", 13, ink, True)
    label(0.04, 0.686, "Linear variance", 10, muted)
    label(0.207, 0.686, "●  t = 80", 10, gray, True)
    label(0.30, 0.686, "●  t = 90", 10, orange, True)
    label(0.548, 0.751, "B    Average contribution of each node", 13, ink, True)
    label(0.548, 0.686, "●  Linear variance", 10, orange, True)
    label(0.726, 0.686, "●  Cosine", 10, teal, True)
    ax = fig.add_axes([0.184, 0.23, 0.302, 0.403])
    ay = fig.add_axes([0.646, 0.23, 0.303, 0.403])
    for a in (ax, ay):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
        a.grid(axis="x", color=rule)
    rows = sorted(read("grids.csv", linear), key=lambda r: int(r["mask"]))
    ticks = []
    for j, m in enumerate([0, 8, 4, 12, 2, 10, 6, 14]):
        l, r = rows[m : m + 2]
        ticks.append("  ·  ".join(l["nodes"].split()[2:5]))
        x, y = [100 * int(z["hits"]) / int(z["n"]) for z in (l, r)]
        ax.plot([x, y], [j, j], lw=2.5, color="#D9C4B6")
        ax.scatter(
            [x, y], [j, j], s=53, color=[gray, orange], zorder=3, edgecolor="white"
        )
    ax.set(
        yticks=range(8),
        yticklabels=ticks,
        xlim=(88, 94),
        ylim=(7.6, -0.6),
        xticks=range(88, 95, 2),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Classifier match rate", labelpad=8, color=muted)
    ax.set_ylabel("Other three nodes", labelpad=11, color=muted)
    ay.axvline(0, color="#98AAB6", lw=1)
    ticks = []
    for idx, (kind, col) in enumerate([(linear, orange), ("cosine", teal)]):
        for row in read("effects.csv", kind):
            i = int(row["node"]) - 1
            y = i * 2 + idx
            value = float(row["shapley_pp"])
            ticks.append((y, row["from"] + " → " + row["to"]))
            ay.barh(y, value, height=0.62, color=col)
            ay.text(
                max(0, value) + 0.11,
                y,
                f"{value:+.2f}",
                va="center",
                fontsize=10,
                color=col,
                weight="bold",
            )
    ay.set(
        yticks=range(8),
        yticklabels=[t[1] for t in sorted(ticks)],
        ylim=(7.6, -0.6),
        xlim=(-0.32, 5.25),
        xticks=range(6),
    )
    ay.set_xlabel(
        "Contribution to match rate (percentage points)", labelpad=8, color=muted
    )
    label(
        0.042,
        0.063,
        "Each line in A holds the other nodes fixed. In B, each contribution averages the change over all 24 orders of switching the four nodes.",
        9.5,
        muted,
    )
    fig.savefig(ROOT / "attribution.png", facecolor="white")


if __name__ == "__main__":
    main()
