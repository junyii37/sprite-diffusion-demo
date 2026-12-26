"""Offline model checks. Pass --data DIR to independently verify the mirror split."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from PIL import Image

from sprite_diffusion.diffusion import CLASSES, T, dataset, fold, loss, schedule, unfold
from sprite_diffusion.paths import BASELINE
from sprite_diffusion.sample import generate, load
from sprite_diffusion.schedules import integer_grid, targets

COUNTS = {"train": [102, 546, 102, 578, 136], "heldout": [18, 96, 18, 102, 24]}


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
    for k in range(1, T + 1):
        original = torch.linspace(T, 0, k + 1).round().int().tolist()
        assert list(integer_grid(targets(kind, "time", k))) == original
    time = (100, 80, 60, 40, 20, 0)
    angle = integer_grid(targets(kind, "angle", 5))
    variance = integer_grid(targets(kind, "variance", 5))
    if kind == "cosine":
        assert angle == time and variance == (100, 70, 56, 44, 30, 0)
    else:
        assert variance == time and angle == (100, 90, 65, 35, 10, 0)
    assert torch.equal(generate(net, z, lab, 5), generate(net, z, lab, 5, grid=time))
    assert not torch.equal(
        generate(net, z, lab, 5, grid=angle), generate(net, z, lab, 5, grid=variance)
    )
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


def check_split(report, data):
    assert report["classes"] == CLASSES and report["split"] == "mirror"
    assert report["unique_rgb"] == sum(map(sum, COUNTS.values()))
    assert report["after"] == {"rgb": 0, "flipped_rgb": 0, "mask_either_direction": 0}
    fingerprint = report["train_sha256"]
    assert len(bytes.fromhex(fingerprint)) == 32
    for name, counts in COUNTS.items():
        part = report[name]
        assert part["images"] == sum(counts), f"{name} image count"
        assert part["images_per_class"] == counts, f"{name} label counts"
        assert part["groups"] == {"train": 506, "heldout": 90}[name]
        for field in ("rgb_sha256", "one_hot_sha256"):
            assert len(bytes.fromhex(part[field])) == 32, f"{name} {field}"
    if data is None:
        return fingerprint, None

    # Recompute from returned tensors, independently of the grouping algorithm.
    # The batch axis is gone here, so axis 1 of a single HWC or HW row is width.
    def mirror_keys(rows):
        return {min(row.tobytes(), row[:, ::-1].tobytes()) for row in rows}

    pixels, masks = [], []
    for name, (x, y) in zip(COUNTS, dataset(data), strict=True):
        assert x.shape == (sum(COUNTS[name]), 16, 16, 3)
        assert y.shape == (len(x), len(CLASSES))
        assert ((y == 0) | (y == 1)).all() and (y.sum(1) == 1).all()
        assert y.sum(0).tolist() == COUNTS[name], f"{name} label counts"
        rgb = ((x + 1) * 127.5).round().byte().numpy()
        assert len({r.tobytes() for r in rgb}) == len(x), f"{name} RGB duplicates"
        pixels.append(mirror_keys(rgb))
        masks.append(mirror_keys(rgb.min(axis=3) < 240))
        part = report[name]
        assert len(masks[-1]) == part["groups"], f"{name} mirror group count"
        images, labels = rgb.tobytes(), y.byte().numpy().tobytes()
        assert hashlib.sha256(images).hexdigest() == part["rgb_sha256"], name
        assert hashlib.sha256(labels).hexdigest() == part["one_hot_sha256"], name
        if name == "train":
            assert hashlib.sha256(images + labels).hexdigest() == fingerprint
    assert pixels[0].isdisjoint(pixels[1]), "Shared RGB image or horizontal reflection"
    assert masks[0].isdisjoint(masks[1]), (
        "Shared foreground mask or horizontal reflection"
    )
    assert len(pixels[0] | pixels[1]) == report["unique_rgb_modulo_flip"]
    print("No shared RGB or foreground masks, including horizontal reflections.")
    return fingerprint, (x, y)


def check_counts(row, counts):
    assert row["counts"] == counts
    for key in ("hits", "copies"):
        assert all(
            type(n) is int and 0 <= n <= total
            for n, total in zip(row[key], counts, strict=True)
        ), key
    macro = sum(n / total for n, total in zip(row["hits"], counts)) / len(counts)
    assert math.isclose(row["macro"], macro, abs_tol=1e-12)


def check_evaluation(record):
    assert record["classes"] == CLASSES
    check_counts(record["real"], COUNTS["heldout"])
    assert not any(record["real"]["copies"]), "Held-out RGB copy detected"
    n = record["n"]
    assert type(n) is int and n >= 32
    cases = {("ddpm", T, 1.5)}
    cases.update(("ddim", k, 1.5) for k in (T, 20, 10, 5))
    cases.update(("ddim", 20, w) for w in (0, 1, 2, 3))
    for row in record["rows"]:
        key = row["alg"], row["steps"], row["cfg"]
        assert key in cases, f"Unexpected or duplicate case {key}"
        cases.remove(key)
        check_counts(row, [n] * len(CLASSES))
        if row["cfg"] == 0:
            assert sum(row["hits"]) == n, "CFG=0 should ignore the target"
        if key == ("ddim", 20, 1.5):
            endpoints = row["hits"]
    assert not cases, f"Missing cases {cases}"
    mix = record["mixture"]
    assert [row["weight"] for row in mix] == [0, 0.25, 0.5, 0.75, 1]
    for row in mix:
        preds = row["predictions"]
        assert len(preds) == len(CLASSES) and sum(preds) == n
        assert all(type(i) is int and i >= 0 for i in preds)
    for i in (0, -1):
        assert mix[i]["predictions"][i] == endpoints[i], "Mixed endpoint mismatch"


def check_run(folder, kind, fingerprint):
    path = folder / "model.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    train = json.loads((folder / "train.json").read_text(encoding="utf-8"))
    evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    settings = train["settings"]
    assert settings.get("split") == evaluation.get("split") == "mirror", (
        f"Expected mirror-disjoint training and evaluation in {folder}"
    )
    assert settings["train_sha256"] == evaluation["train_sha256"] == fingerprint, folder
    assert settings["schedule"] == evaluation["schedule"] == kind, folder
    assert train["model_sha256"] == evaluation["model_sha256"] == digest, path
    assert settings["train_size"] == sum(COUNTS["train"])
    assert settings["test_size"] == sum(COUNTS["heldout"])
    assert train["history"][-1]["step"] == settings["steps"]
    check_evaluation(evaluation)
    for name, columns in [
        ("classes", 8),
        ("mixture", 8),
        ("samplers", 10),
        ("guidance", 10),
    ]:
        with Image.open(folder / f"{name}.png") as sheet:
            # Five rows of 16 px tiles scaled 6x, with 4 px gaps.
            assert sheet.mode == "RGB" and sheet.size == (columns * 100 - 4, 496), name
            sheet.verify()
    net = load(path)
    assert net.schedule_name == kind
    assert sum(p.numel() for p in net.parameters()) == settings["parameters"]
    return net


def main():
    if not __debug__:
        raise SystemExit(
            "Run python -m tests.baseline without -O to enable regression assertions."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, metavar="DIR", help="also verify the raw dataset split"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(16)
    fingerprint, heldout = check_split(
        json.loads((BASELINE / "split.json").read_text(encoding="utf-8")), args.data
    )
    z = torch.randn(len(CLASSES), 16, 16, 3)
    assert torch.equal(unfold(fold(z)), z)
    for kind in ("cosine", "linear-variance"):
        net = check_run(BASELINE / kind, kind, fingerprint)
        check_sampler(net, z, torch.eye(len(CLASSES)))
        if heldout is not None:
            # Match train.py's fixed validation draws and the final EMA checkpoint.
            images, labels = heldout
            g = torch.Generator().manual_seed(837)
            t = torch.randint(1, T + 1, (len(images),), generator=g).float() / T
            eps = torch.randn(images.shape, generator=g)
            with torch.inference_mode():
                measured = loss(net, images, labels, t, eps, kind).item()
            record = json.loads((BASELINE / kind / "train.json").read_text())
            expected = record["history"][-1]["heldout"]
            assert math.isclose(measured, expected, abs_tol=1e-5), (
                f"{kind} held-out loss mismatch"
            )
            print(f"{kind}: reproduced held-out loss {measured:.6f}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
