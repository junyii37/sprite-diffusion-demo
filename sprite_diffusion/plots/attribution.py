"""Plot all one-node contrasts behind the five-step sprite result."""

import argparse
import csv
from pathlib import Path

import matplotlib

from sprite_diffusion.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sprite_diffusion.schedules import MODELS


def read(folder, table):
    with (folder / table).open() as f:
        return [r for r in csv.DictReader(f) if r["metric"] == "cnn"]


def plot(folder):
    diffs = read(folder, "sprite_contrasts.csv")
    nodes = read(folder, "sprite_nodes.csv")
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#142e42"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.55), dpi=180)
    fig.subplots_adjust(left=0.107, right=0.978, bottom=0.216, top=0.802, wspace=0.38)
    for ax, kind, title, color in zip(
        axes,
        MODELS,
        ["Cosine training", "Linear variance training"],
        ["#006d72", "#b34b12"],
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.set_xlim(-0.69, 4.22)
        ax.set_ylim(-0.53, 3.53)
        ax.set_axisbelow(True)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid(axis="x", color="#dce5e9", lw=1)
        ax.axvline(0, color="#91a3ae", lw=1.1)
        ax.tick_params(length=0, pad=5, colors="#344d60")
        ax.set_title(title, loc="left", color=color, size=13, weight="bold", pad=10)
        labels = []
        for node in range(1, 5):

            def group(rows, kind=kind, node=node):
                return [
                    r for r in rows if r["model"] == kind and int(r["node"]) == node
                ]

            block = group(diffs)
            a = block[0]["before"].split()[node]
            b = block[0]["after"].split()[node]
            labels.append(f"{node}    {a} → {b}")
            scores = np.array([float(r["delta"]) for r in block])
            center = np.mean([float(r["shapley"]) for r in group(nodes)])
            row = 4 - node
            if len(scores) != 32:
                raise ValueError("Expected eight contrasts per model")
            # Keep the four training runs on separate tracks in each row.
            offsets = np.repeat([0.195, 0.065, -0.065, -0.195], 8)
            ax.scatter(
                scores, row + offsets, s=14, alpha=0.49, color=color, lw=0, zorder=3
            )
            ax.scatter(
                center,
                row,
                marker="D",
                s=50,
                color=color,
                edgecolor="white",
                linewidth=0.9,
                zorder=5,
            )
            label = f"{center:+.2f}".replace("-", "−")
            ax.text(
                2.28 if node == 1 else 0.78,
                row,
                label,
                color=color,
                ha="right" if node == 1 else "left",
                va="center",
                size=11,
                weight="bold",
            )
        ax.set_yticks([3, 2, 1, 0], labels)
        ax.set_xlabel("Change in CNN match rate (pp)", labelpad=6, color="#344d60")
    fig.savefig(
        folder / "nodes.png", bbox_inches="tight", pad_inches=0.05, facecolor="white"
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=RESULTS / "attribution")
    plot(p.parse_args().folder)
