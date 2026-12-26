"""Figures, matched sample plate and LaTeX tables for the replication note."""

import argparse
import csv
from pathlib import Path

import matplotlib

from sprite_diffusion.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from sprite_diffusion.schedules import (
    BUDGETS,
    CFG,
    LABELS,
    MODELS,
    NOISE,
    SEEDS,
    schedule,
)

INK = "#142E42"
MUTED = "#4B6374"
GREY = "#DCE5E9"
TEAL = "#006D72"
ORANGE = "#AB4914"
VIOLET = "#595199"
DISPLAY = {"cosine": "Cosine", "linear-variance": "Linear variance"}


def read(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def series(rows, key, **filters):
    selected = {
        int(r["seed"]): float(r[key])
        for r in rows
        if all(r[k] == str(v) for k, v in filters.items())
    }
    return np.array([selected[s] for s in SEEDS[1:]])


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
        }
    )


def axes(figure, box, title, ylabel):
    ax = figure.add_axes(box)
    ax.grid(axis="y", color=GREY, lw=0.85)
    ax.set_axisbelow(True)
    ax.set_title(title, pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return ax


def point_range(ax, values, color, x, marker="o"):
    avg = values.mean(axis=1)
    ax.vlines(x, values.min(axis=1), values.max(axis=1), color=color, lw=1.6, zorder=2)
    ax.scatter(
        x, avg, s=51, marker=marker, edgecolor="white", lw=0.8, color=color, zorder=4
    )
    return avg


def overview(root):
    pairs = read(root, "pairs")
    fig = plt.figure(figsize=(11.6, 4.85), dpi=180)
    fig.text(
        0.045,
        0.91,
        "DDIM grid effects across training seeds",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.045,
        0.845,
        "Four new pairs of models    /    2,560 class requests per setting    /    Dots show means and vertical lines span the four seeds",
        color=MUTED,
        fontsize=10,
    )
    left = axes(
        fig,
        [0.095, 0.22, 0.34, 0.46],
        "A    Gap between models at five steps",
        "Absolute gap (pp)",
    )
    right = axes(
        fig,
        [0.59, 0.22, 0.37, 0.46],
        "B    Sensitivity to grid spacing",
        "Grid sensitivity (pp)",
    )
    values = np.stack(
        [
            series(pairs, "abs_" + g + "_gap_pp", budget=5)
            for g in ("time", "angle", "variance")
        ]
    )
    for i, color in enumerate([VIOLET, TEAL, ORANGE]):
        left.bar(i, values[i].mean(), width=0.54, color=color, alpha=0.15)
        m = point_range(left, values[i : i + 1], color, [i])[0]
        left.annotate(
            f"{m:.2f}",
            (i, values[i].max()),
            xytext=(0, 7),
            textcoords="offset points",
            color=color,
            weight="bold",
            ha="center",
        )
    left.set(
        xticks=[0, 1, 2],
        xticklabels=["Time", "Angle", "Variance"],
        xlim=(-0.52, 2.52),
        ylim=(0, values.max() * 1.25),
    )
    v = np.stack([series(pairs, "sensitivity_pp", budget=b) for b in BUDGETS])
    x = np.arange(len(BUDGETS))
    right.plot(x, v.mean(axis=1), color=TEAL, lw=1.75)
    avg = point_range(right, v, TEAL, x)
    for i, m in enumerate(avg):
        right.annotate(
            f"{m:.2f}",
            (i, v[i].max()),
            xytext=(0, 7),
            textcoords="offset points",
            color=TEAL,
            weight="bold",
            ha="center",
        )
    right.set(
        xticks=x, xticklabels=BUDGETS, xlim=(-0.33, 4.33), ylim=(0, v.max() * 1.25)
    )
    right.set_xlabel("DDIM steps", labelpad=7)
    left.set_xlabel("Spacing rule", labelpad=7)
    fig.text(
        0.045,
        0.045,
        "A compares the two training schedules. B measures how much the CNN match rate changes when only the grid changes.",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(root / "overview.png", facecolor="white")
    plt.close(fig)


def paper_plot(root):
    budget = read(root, "budget")
    fig = plt.figure(figsize=(9.2, 3.2), dpi=240)
    ax = axes(
        fig,
        [0.09, 0.215, 0.37, 0.575],
        "A    Effect of changing grids",
        "Angle minus variance (pp)",
    )
    bx = axes(
        fig,
        [0.605, 0.215, 0.37, 0.575],
        "B    How often predictions change",
        "Different CNN labels (%)",
    )
    x = np.arange(len(BUDGETS))
    for axis, field in [(ax, "delta_pp"), (bx, "changed_label_pct")]:
        limit = 0
        low = 0
        for k, shift, color, marker in zip(
            MODELS, (-0.05, 0.05), (TEAL, ORANGE), ("s", "o"), strict=True
        ):
            vals = np.stack([series(budget, field, model=k, budget=b) for b in BUDGETS])
            line = point_range(axis, vals, color, x + shift, marker)
            axis.plot(x + shift, line, lw=1.65, color=color, label=DISPLAY[k])
            limit = max(limit, np.max(vals))
            low = min(low, np.min(vals))
        axis.axhline(0, lw=1, color="#91A4B0")
        axis.set(
            xticks=x,
            xticklabels=BUDGETS,
            xlim=(-0.32, len(x) - 0.68),
            ylim=(low - 0.06 * (limit - low), limit + 0.10 * (limit - low)),
        )
        axis.set_xlabel("DDIM steps", labelpad=5)
    fig.legend(
        [
            plt.Line2D([], [], color=c, marker=m)
            for c, m in [(TEAL, "s"), (ORANGE, "o")]
        ],
        [DISPLAY[k] for k in MODELS],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.017),
    )
    fig.savefig(root / "budget.png", facecolor="white")
    plt.close(fig)


def sprites(root, models):
    """First three draws, first replication and first noise batch. No selection by score."""
    import torch

    from sprite_diffusion.experiments.nodes import noise
    from sprite_diffusion.sample import generate, load

    torch.set_num_threads(1)
    seed = SEEDS[1]
    z = noise(NOISE[0])[:32]
    c = LABELS.index("spell")
    context = torch.eye(len(LABELS))[c].expand(len(z), -1)
    w, h, dpi = 2290, 690, 200
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)

    def label(x, y, text, bold=False, color=INK, ha="left"):
        fig.text(
            x / w,
            1 - y / h,
            text,
            fontsize=12,
            weight="bold" if bold else "normal",
            color=color,
            va="center",
            ha=ha,
        )

    for col, b in enumerate(BUDGETS):
        label(468 + 404 * col, 35, f"{b} steps", True, ha="center")
    for index, m in enumerate(MODELS):
        net = load(models / str(seed) / m / "model.pt")
        by_name = {
            a: (name, p["grid"])
            for name, p in schedule(m).items()
            for a in p["aliases"]
        }
        with np.load(root / f"{seed}-{m}.npz", allow_pickle=False) as archive:
            names = archive["names"].tolist()
            preds = archive["predictions"][0]
        y = 72 + index * 319
        label(5, y + 25, DISPLAY[m].split()[0], True)
        for row, space in enumerate(("angle", "variance")):
            top = y + row * 150
            label(5, top + 85, space.title(), color=MUTED)
            for col, b in enumerate(BUDGETS):
                name, grid = by_name[f"{space}_{b}"]
                raw = generate(net, z, context, b, CFG, grid=grid)
                rgb = ((raw[:3] + 1) * 127.5).round().clamp(0, 255).byte().numpy()
                for i in range(3):
                    x = 280 + col * 404 + 128 * i
                    axis = fig.add_axes([x / w, 1 - (top + 112) / h, 112 / w, 112 / h])
                    axis.imshow(rgb[i], interpolation="nearest")
                    axis.set_axis_off()
                    hit = preds[names.index(name), c, i] == c
                    color = TEAL if hit else ORANGE
                    fig.add_artist(
                        Rectangle(
                            (x / w, 1 - (top + 126) / h),
                            112 / w,
                            5 / h,
                            transform=fig.transFigure,
                            color=color,
                            lw=0,
                        )
                    )
    fig.savefig(root / "samples.png", facecolor="white")
    plt.close(fig)


def tex_rows(root):
    """Generate the two table bodies from seed-level values, always before rounding."""
    nodes = read(root, "nodes")
    pairs = read(root, "pairs")
    first = read(root, "first")
    budget = read(root, "budget")

    def get(rows, metric, **filters):
        matches = [
            float(r[metric])
            for r in rows
            if all(r[k] == str(v) for k, v in filters.items())
        ]
        if len(matches) != 1:
            raise ValueError(filters)
        return matches[0]

    def row(label, values):
        return " & ".join([label, *(f"{v:.2f}" for v in values)]) + " " + r"\\"

    seeds = []
    for s in SEEDS:
        vals = [
            get(pairs, k + "_gap_pp", seed=s, budget=5)
            for k in ("time", "angle", "variance")
        ]
        vals += [get(nodes, "shapley_pp", seed=s, model=m, node=1) for m in MODELS]
        vals += [
            get(first, "delta_pp", seed=s, model="linear-variance", t=96, reference=t)
            for t in (90, 99)
        ]
        seeds.append(vals)
    arr = np.asarray(seeds[1:])
    lines = [row(str(s), v) for s, v in zip(SEEDS, seeds, strict=True)]
    lines.insert(1, r"\midrule")
    lines += [
        r"\midrule",
        row("New mean", arr.mean(axis=0)),
        row("New SD", arr.std(axis=0, ddof=1)),
    ]
    (root / "seeds.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for b in BUDGETS:
        vals = [
            series(budget, s + "_pct", model=m, budget=b).mean()
            for m in MODELS
            for s in ("angle", "variance")
        ]
        vals += [
            series(pairs, k, budget=b).mean()
            for k in ("sensitivity_pp", "nonspell_sensitivity_pp", "changed_label_pct")
        ]
        lines.append(row(str(b), vals))
    (root / "budgets.tex").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=RESULTS / "robust")
    p.add_argument("--models", type=Path, default=RESULTS / "robust/models")
    p.add_argument("--skip-samples", action="store_true")
    args = p.parse_args()
    setup()
    tex_rows(args.root)
    overview(args.root)
    paper_plot(args.root)
    if not args.skip_samples:
        sprites(args.root, args.models)


if __name__ == "__main__":
    main()
