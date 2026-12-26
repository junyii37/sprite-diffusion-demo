"""Verify both ten-class splits, test scores and paired sampling against the archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sprite_diffusion.diffusion import split_fingerprint
from sprite_diffusion.evaluate import make_probe
from sprite_diffusion.experiments.nodes import noise
from sprite_diffusion.paths import RESULTS
from sprite_diffusion.sample import generate, load
from sprite_diffusion.schedules import CFG, MODELS, NOISE
from sprite_diffusion.transfer_data import SOURCES, transfer_data

ROOT = RESULTS / "transfer"


def check_split(dataset, data, folder):
    (x, y), (vx, vy) = transfer_data(data, dataset)
    all_keys = set()
    info = json.loads((folder / "protocol.json").read_text())
    for a, b, n, label in [(x, y, 500, "train"), (vx, vy, 100, "test")]:
        if not (
            a.shape == (n * 10, 16, 16, 3)
            and b.sum(0).tolist() == [n] * 10
            and torch.equal(a, a[:, :, :, :1].expand_as(a))
            and split_fingerprint(a, b) == info[label]
        ):
            raise ValueError(f"Unexpected {label} data")
        for row in ((a[..., 0] + 1) * 127.5).round().byte().numpy():
            key = min(row.tobytes(), row[:, ::-1].tobytes())
            if key in all_keys:
                raise ValueError("Duplicate or flipped image")
            all_keys.add(key)
    probe = make_probe(10).to(memory_format=torch.channels_last).eval()
    probe.load_state_dict(
        torch.load(folder / "probe.pt", map_location="cpu", weights_only=True)
    )
    pred = probe(vx.permute(0, 3, 1, 2)).argmax(1)
    cm = torch.bincount(vy.argmax(1) * 10 + pred, minlength=100).reshape(10, 10)
    if cm.tolist() != info["test_confusion"]:
        raise ValueError("Test confusion matrix mismatch")
    print(
        dataset,
        len(all_keys),
        "distinct images in either orientation,",
        int(cm.trace()),
        "test matches",
    )
    return probe, info, vx[vy[:, 0] == 1]


@torch.inference_mode()
def check(data, root):
    for dataset in SOURCES:
        folder = root / dataset
        probe, info, real = check_split(dataset, data, folder)
        for kind in MODELS:
            net = load(folder / kind / "model.pt")
            with np.load(folder / (kind + ".npz")) as ref:
                expected = ref["predictions"]
                metrics = ref["metrics"]
            z = noise(NOISE[0])
            common = noise(NOISE[0])[:32]
            sprite = np.array(Image.open(folder / (kind + ".png")))
            # A direct call to the sampler independently checks the memoized path code.
            for line, mask in enumerate((0, 1, 15)):
                grid = info["paths"][kind][mask]
                for c, label in enumerate(torch.eye(10)):
                    full = c == 0
                    inputs = z if full else common
                    result = torch.cat(
                        [
                            generate(
                                net,
                                chunk,
                                label.expand(len(chunk), -1),
                                5,
                                CFG,
                                grid=grid,
                            )
                            for chunk in inputs.split(32)
                        ]
                    )
                    tile = ((result[0] + 1) * 127.5).round().byte().numpy()
                    if not np.array_equal(
                        tile,
                        sprite[
                            line * 100 : line * 100 + 96 : 6, c * 100 : c * 100 + 96 : 6
                        ],
                    ):
                        raise ValueError("Example image mismatch")
                    labels = probe(result.permute(0, 3, 1, 2)).argmax(1).numpy()
                    if not np.array_equal(labels, expected[0, mask, c, : len(inputs)]):
                        raise ValueError("Match counts disagree with the archive")
                    if full:
                        x = result.flatten(1).double() / 2
                        spread = torch.pdist(x).mean() / x.shape[1] ** 0.5
                        # All-pairs distances give an independent double-precision
                        # calculation of the energy statistic for the first class.
                        y = real.flatten(1).double() / 2
                        energy = (
                            2 * torch.cdist(x, y).mean()
                            - torch.cdist(x, x).mean()
                            - torch.cdist(y, y).mean()
                        ) / x.shape[1] ** 0.5
                        if not np.allclose(
                            [float(spread), float(energy)],
                            metrics[0, mask, c],
                            atol=1e-6,
                            rtol=0.0,
                        ):
                            raise ValueError("Pixel metrics mismatch")
            print(
                dataset,
                kind,
                "verified 30 displayed images and all three comparison paths",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    check(args.data, args.root)
