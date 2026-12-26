"""Fixed design for the training-seed and DDIM budget experiments. No model imports."""

import itertools
import math
from functools import cache

SEEDS = (201, 202, 203, 204, 205)
NOISE = (920100, 920101, 920102, 920103)
BUDGETS = (3, 5, 10, 20, 50)
MODELS = ("cosine", "linear-variance")
DEFAULT = dict(zip(MODELS, ("angle", "variance"), strict=True))
SELECTED = {"cosine": 85, "linear-variance": 96}
LABELS = ("hero", "non-hero", "food", "spell", "side-facing")
N = 128
CFG = 1.5


def targets(model, spacing, steps):
    if model not in MODELS or spacing not in ("time", "angle", "variance"):
        raise ValueError((model, spacing))
    if not 1 <= steps <= 100:
        raise ValueError(steps)
    if spacing == "time" or spacing == DEFAULT[model]:
        # Multiply before dividing so half-index ties (e.g. 57.5) stay exact.
        return tuple(100 * k / steps for k in range(steps, -1, -1))
    result = []
    for k in range(steps + 1):
        q = k / steps
        if spacing == "angle":
            u = math.sin(math.pi * q / 2) ** 2
        else:
            u = 2 * math.asin(math.sqrt(q)) / math.pi
        result.append(100 * u)
    return tuple(reversed(result))


def integer_grid(ideal):
    """Minimize squared time error under strict ordering, keeping both endpoints."""
    rounded = tuple(map(round, ideal))
    if len(set(rounded)) == len(rounded):
        return rounded
    # Ascending path. A state stores the best prefix terminating at each index.
    paths = {0: (0.0, (0,))}
    steps = len(ideal) - 1
    for i, x in enumerate(reversed(ideal[1:-1]), 1):
        choices = {}
        for t in range(i, 101 - steps + i):
            cost, prefix = min(pair for end, pair in paths.items() if end < t)
            choices[t] = (cost + (t - x) ** 2, prefix + (t,))
        paths = choices
    return (100,) + min(paths.values())[1][::-1]


@cache
def schedule(model):
    """Map each distinct trajectory to all names that denote it."""
    paths = {}

    def add(name, grid):
        if not (
            grid[0] == 100
            and grid[-1] == 0
            and all(a > b for a, b in itertools.pairwise(grid))
        ):
            raise ValueError((name, grid))
        paths.setdefault(grid, []).append(name)

    grids = {}
    for b in BUDGETS:
        for method in ("time", "angle", "variance"):
            path = integer_grid(targets(model, method, b))
            if len(path) != b + 1:
                raise ValueError("Budget mismatch")
            grids[b, method] = path
            add(f"{method}_{b}", path)
        if grids[b, "time"] != grids[b, DEFAULT[model]]:
            raise ValueError("Time-grid alias mismatch")
    for mask in range(16):
        middle = tuple(
            grids[5, "angle" if mask & (1 << i) else "variance"][i + 1]
            for i in range(4)
        )
        add(f"mask_{mask:02d}", (100, *middle, 0))
    for t in sorted({80, 90, 99, SELECTED[model]}):
        add(f"first_{t}", (100, t, 60, 40, 20, 0))
    return {
        names[0]: {"grid": list(path), "aliases": names}
        for path, names in paths.items()
    }


def design():
    return {
        "training_seeds": list(SEEDS),
        "new_training_seeds": list(SEEDS[1:]),
        "sampling_seeds": list(NOISE),
        "noise_per_batch": N,
        "classes": list(LABELS),
        "steps": list(BUDGETS),
        "cfg": CFG,
        "probe_seed": 31415,
        "split": "mirror",
        "selected_first": SELECTED,
        "paths": {m: schedule(m) for m in MODELS},
    }
