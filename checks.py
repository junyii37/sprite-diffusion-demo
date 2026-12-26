"""Offline regression checks for training math, both samplers and browser parity."""

import argparse
import json
import subprocess
from pathlib import Path

import torch

from build_demo import export_model
from diffusion import T, fold, schedule, unfold
from sample import generate, load

ROOT = Path(__file__).resolve().parent


def check_sampler(net, z, lab):
    kind = net.schedule_name
    t = torch.linspace(0, 1, T + 1)
    a, s = schedule(t, kind)
    assert a[0] == 1 and s[0] == 0 and a[-1].abs() < 1e-6 and s[-1] == 1
    assert (a[1:] < a[:-1]).all() and (s[1:] > s[:-1]).all()
    assert torch.allclose(a.square() + s.square(), torch.ones_like(a))
    x = torch.rand_like(z) * 2 - 1
    a, s = schedule(torch.rand(len(z)), kind)
    vt = a * z - s * x
    assert torch.allclose(a * (a * x + s * z) - s * vt, x, atol=1e-6)

    p = generate(net, z, lab, 10, 1.5, seed=0)
    q = generate(net, z, lab, 10, 1.5, seed=500)
    assert torch.equal(p, q)
    assert not torch.allclose(p, generate(net, z, lab.roll(1, 0), 10, 1.5))
    assert torch.equal(
        generate(net, z, lab, 10, 0), generate(net, z, lab.roll(1, 0), 10, 0)
    )
    a = generate(net, z, lab, T, 1.5, "ddpm", seed=0)
    b = generate(net, z, lab, T, 1.5, "ddpm", seed=1)
    assert not torch.allclose(a, b)
    for output in (a, b, p):
        assert (
            output.shape == z.shape
            and output.isfinite().all()
            and output.abs().max() <= 1
        )
    try:
        generate(net, z, lab, T - 1, alg="ddpm")
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete DDPM chain accepted")


def check_browser(net, path):
    """Use the same noise tensor in JS and PyTorch, without a browser dependency."""
    js = (
        (ROOT / "web/inference.js").read_text(encoding="utf-8")
        + """
    const {weights, config} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    const frames = sampleSprite(decodeModel(weights), config);
    console.log(JSON.stringify(frames.map(frame => Array.from(frame.pixels))));
    """
    )
    config = {
        "context": [0.5, 0, 0, 0, 0.5],
        "steps": 20,
        "cfg": 1.5,
        "seed": 2026,
        "schedule": net.schedule_name,
    }
    data = {"weights": export_model(path, net.schedule_name), "config": config}
    raw = subprocess.check_output(["node", "-e", js], input=json.dumps(data), text=True)
    frames = torch.tensor(json.loads(raw)).reshape(6, 1, 16, 16, 3)
    expected = generate(net, frames[0], torch.tensor([config["context"]]))
    torch.testing.assert_close(frames[-1], expected, atol=1e-4, rtol=0)
    print(
        net.schedule_name,
        "browser max error:",
        (frames[-1] - expected).abs().max().item(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--web", action="store_true", help="also check JS via Node.js 18+"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(16)
    z = torch.randn(5, 16, 16, 3)
    assert torch.equal(unfold(fold(z)), z)
    for subdir, kind in [("", "cosine"), ("linear-variance", "linear-variance")]:
        path = ROOT / "results" / subdir / "model.pt"
        net = load(path)
        assert net.schedule_name == kind
        check_sampler(net, z, torch.eye(5))
        if args.web:
            check_browser(net, path)
    print("All checks passed.")


if __name__ == "__main__":
    main()
