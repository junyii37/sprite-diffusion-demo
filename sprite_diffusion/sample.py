"""Sample with a user-selected class mixture, step count, seed and CFG strength."""

import argparse
import itertools
import math
from pathlib import Path

import torch
from PIL import Image

from sprite_diffusion.diffusion import CLASSES, SCHEDULES, SpriteNet, T, schedule
from sprite_diffusion.paths import BASELINE
from sprite_diffusion.schedules import integer_grid, targets


def load(path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    state = weights.get("model", weights)
    n_classes = state["emb.0.weight"].shape[1] - 32
    net = SpriteNet(classes=n_classes)
    net.classes = n_classes
    # The first release stored the state dict alone and always used cosine.
    if "model" in weights:
        net.schedule_name = weights["schedule"]
        if net.schedule_name not in SCHEDULES:
            raise ValueError(f"Unknown checkpoint schedule: {net.schedule_name}")
        weights = weights["model"]
    net.load_state_dict(weights)
    return net.eval()


@torch.inference_mode()
def generate(net, z, labels, steps=20, scale=1.5, alg="ddim", seed=99, *, grid=None):
    if not (1 <= steps <= T) or alg not in ["ddim", "ddpm"]:
        raise ValueError("choose ddim or ddpm and 1 to 100 steps")
    if alg == "ddpm" and steps != T:
        raise ValueError("DDPM uses the full chain of 100 steps")
    x = z.clone()
    rng = torch.Generator().manual_seed(seed)
    cond = torch.cat((torch.zeros_like(labels), labels))
    if grid is None:
        grid = torch.linspace(T, 0, steps + 1).round().int().tolist()
    elif (
        alg != "ddim"
        or len(grid) != steps + 1
        or any(type(i) is not int for i in grid)
        or grid[0] != T
        or grid[-1] != 0
        or any(i <= j for i, j in itertools.pairwise(grid))
    ):
        raise ValueError("DDIM requires steps + 1 decreasing integer nodes from T to 0")
    signal, noise = schedule(
        torch.arange(T + 1, dtype=torch.float64) / T, net.schedule_name
    )
    signal, noise = signal.flatten().tolist(), noise.flatten().tolist()
    for i, j in itertools.pairwise(grid):
        ti = torch.full((2 * len(x),), i / T)
        vu, vc = net(torch.cat([x, x]), ti, cond).chunk(2)
        v = vu + scale * (vc - vu)
        a, s = signal[i], noise[i]
        ap, sp = signal[j], noise[j]
        x0 = (a * x - s * v).clamp(-1, 1)
        if alg == "ddim":
            eps = (x - a * x0) / s
            x = ap * x0 + sp * eps
        else:
            beta = 1 - (a / ap) ** 2
            mu = (ap * beta * x0 + (a / ap) * sp**2 * x) / s**2
            x = (
                mu + math.sqrt(beta) * sp / s * torch.randn(x.shape, generator=rng)
                if j
                else mu
            )
    return x.clamp(-1, 1)


def grid_png(path, images, columns, pixel=4, gap=2):
    """Encode model tensors into an integer-scale sprite sheet, without interpolation."""
    n, h, w, _ = images.shape
    rows = (n + columns - 1) // columns
    tiles = ((images + 1) * 127.5).round().clamp(0, 255).byte()
    sheet = torch.full(
        (rows * (pixel * h + gap) - gap, columns * (pixel * w + gap) - gap, 3),
        241,
        dtype=torch.uint8,
    )
    for i, tile in enumerate(tiles):
        row, col = divmod(i, columns)
        y, x = row * (pixel * h + gap), col * (pixel * w + gap)
        sheet[y : y + h * pixel, x : x + w * pixel] = tile.repeat_interleave(
            pixel, 0
        ).repeat_interleave(pixel, 1)
    Image.fromarray(sheet.numpy()).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASELINE / "cosine" / "model.pt")
    p.add_argument("--out", type=Path, default=Path("run/samples.png"))
    p.add_argument("--method", choices=["ddpm", "ddim"], default="ddim")
    p.add_argument("--steps", type=int)
    grids = p.add_mutually_exclusive_group()
    grids.add_argument(
        "--spacing",
        choices=("time", "angle", "variance"),
        default="time",
        help="DDIM spacing rule for the checkpoint's noise schedule (default: time)",
    )
    grids.add_argument(
        "--grid",
        nargs="+",
        type=int,
        metavar="T",
        help="explicit DDIM path, e.g. --grid 100 90 60 40 20 0",
    )
    p.add_argument("--cfg", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--columns", type=int, default=8)
    p.add_argument(
        "--context",
        nargs="+",
        type=float,
        help="one weight per class, sprite order: " + ", ".join(CLASSES),
    )
    args = p.parse_args()
    if args.columns < 1:
        p.error("columns must be positive")
    if not math.isfinite(args.cfg) or (
        args.context and not all(map(math.isfinite, args.context))
    ):
        p.error("CFG and context weights must be finite")
    k = args.steps if args.steps is not None else (T if args.method == "ddpm" else 20)
    if args.grid is not None:
        if args.method != "ddim":
            p.error("an explicit grid requires DDIM")
        if (
            args.grid[0] != T
            or args.grid[-1] != 0
            or any(a <= b for a, b in itertools.pairwise(args.grid))
        ):
            p.error(f"grid must decrease strictly from {T} to 0")
        if args.steps is not None and args.steps != len(args.grid) - 1:
            p.error("grid must contain steps + 1 indices")
        k = len(args.grid) - 1
    if not 1 <= k <= T:
        p.error(f"steps must be between 1 and {T}")
    if args.method == "ddpm" and (k != T or args.spacing != "time"):
        p.error(f"DDPM requires {T} consecutive timesteps")
    torch.set_num_threads(4)
    net = load(args.model)
    if args.context is not None and len(args.context) != net.classes:
        p.error(f"This checkpoint takes {net.classes} class weights")
    labels = (
        torch.eye(net.classes) if args.context is None else torch.tensor([args.context])
    )
    n = args.columns
    z = torch.randn(n, 16, 16, 3, generator=torch.Generator().manual_seed(args.seed))
    grid = None
    if args.method == "ddim":
        grid = args.grid or integer_grid(targets(net.schedule_name, args.spacing, k))
        name = "custom" if args.grid else args.spacing
        print(f"DDIM grid ({name}):", *grid)
    images = torch.cat(
        [
            generate(
                net,
                z,
                c.expand(n, -1),
                k,
                args.cfg,
                args.method,
                args.seed + 1,
                grid=grid,
            )
            for c in labels
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid_png(args.out, images, n, 6, 4)
    print(args.out)


if __name__ == "__main__":
    main()
