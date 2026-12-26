"""Train from scratch or benchmark a short run on the same data and network."""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

import torch

from sprite_diffusion.diffusion import (
    SCHEDULES,
    SpriteNet,
    T,
    dataset,
    loss,
    split_fingerprint,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument(
        "--dataset", choices=("sprites", "mnist", "fashion"), default="sprites"
    )
    p.add_argument("--out", default="run")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=201)
    p.add_argument("--device", default="cpu")
    p.add_argument("--schedule", choices=SCHEDULES, default="cosine")
    args = p.parse_args()
    if min(args.steps, args.batch, args.threads) < 1:
        p.error("steps, batch and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "model.pt").exists():
        raise SystemExit("Pick a fresh output directory with --out.")
    if args.dataset == "sprites":
        (x, y), (vx, vy) = dataset(args.data)
    else:
        from sprite_diffusion.transfer_data import transfer_data

        (x, y), (vx, vy) = transfer_data(args.data, args.dataset)
    training_id = split_fingerprint(x, y)
    device = args.device
    x, y, vx, vy = (q.to(device) for q in (x, y, vx, vy))
    model = SpriteNet(classes=y.shape[1]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    g = torch.Generator().manual_seed(837)
    vt = torch.randint(1, T + 1, (len(vx),), generator=g).float().to(device) / T
    ve = torch.randn(vx.shape, generator=g).to(device)
    settings = {
        "schedule": args.schedule,
        "split": "mirror" if args.dataset == "sprites" else args.dataset + "-balanced",
        "train_sha256": training_id,
        "steps": args.steps,
        "batch": args.batch,
        "threads": args.threads,
        "seed": args.seed,
        "device": device,
        "processor": platform.machine(),
        "system": platform.system(),
        "torch": str(torch.__version__),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_size": len(x),
        "test_size": len(vx),
    }
    print(settings, flush=True)
    start = time.perf_counter()
    losses = []
    log = []
    # Balanced training draws make rare contexts visible to the denoiser.
    weights = (1 / y.sum(0))[y.argmax(1)]
    for j in range(1, args.steps + 1):
        idx = torch.multinomial(weights, args.batch, replacement=True)
        u = x[idx]
        context = y[idx] * (torch.rand(args.batch, 1, device=device) > 0.15)
        t = torch.randint(1, T + 1, (len(u),), device=device).float() / T
        l = loss(model, u, context, t, torch.randn_like(u), args.schedule)
        lr = (
            0.0012
            * min(j / 200, 1)
            * (0.55 + 0.45 * math.cos(math.pi * j / args.steps))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()),
                list(model.parameters()),
                max(0.005, 2 / (j + 1)),
            )
        losses.append(l.detach())
        if j in [1, 50, 200, args.steps] or j % 500 == 0:
            with torch.no_grad():
                val = loss(ema, vx, vy, vt, ve, args.schedule).item()
                score = torch.stack(losses).mean().item()
                losses.clear()
            elapsed = time.perf_counter() - start
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                1048576 if sys.platform == "darwin" else 1024
            )
            row = {
                "step": j,
                "train": round(score, 6),
                "heldout": round(val, 6),
                "seconds": round(elapsed, 3),
                "peak_mib": round(rss, 1),
            }
            print(row, flush=True)
            log.append(row)
            torch.save(
                {"model": ema.state_dict(), "schedule": args.schedule, "step": j},
                root / "weights.tmp",
            )
            os.replace(root / "weights.tmp", root / "model.pt")
            sha = hashlib.sha256((root / "model.pt").read_bytes()).hexdigest()
            (root / "train.json").write_text(
                json.dumps(
                    {"settings": settings, "history": log, "model_sha256": sha},
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
