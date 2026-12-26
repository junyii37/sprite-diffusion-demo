"""Fixed ten-class subsets of MNIST and Fashion-MNIST for the DDIM experiment."""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SOURCES = {
    "mnist": "https://raw.githubusercontent.com/fgnt/mnist/master/",
    "fashion": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
}
HASHES = {
    "fashion/t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "fashion/t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "fashion/train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "fashion/train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "mnist/t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "mnist/t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "mnist/train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "mnist/train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}


def load_idx(root, name, file, dims):
    key = name + "/" + file
    dest = Path(root) / "transfer" / key
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCES[name] + file, timeout=90) as r:
            raw = r.read()
    else:
        raw = dest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[key]:
        raise ValueError(f"Unexpected data in {key}")
    if not dest.exists():
        dest.write_bytes(raw)
    content = gzip.decompress(raw)
    code, *shape = struct.unpack_from(">" + "I" * (dims + 1), content)
    if code != 2048 + dims or (dims == 3 and shape[1:] != [28, 28]):
        raise ValueError(f"Unexpected IDX header for {file}")
    return np.frombuffer(content, np.uint8, offset=4 * (dims + 1)).reshape(shape)


def transfer_data(root, name):
    seen = set()

    def select(split, n):
        imgs = load_idx(root, name, f"{split}-images-idx3-ubyte.gz", 3)
        labels = load_idx(root, name, f"{split}-labels-idx1-ubyte.gz", 1)
        if len(imgs) != len(labels):
            raise ValueError("Mismatched labels")
        chosen = []
        for c in range(10):
            ids = np.flatnonzero(labels == c)[: n + 500]
            src = torch.from_numpy(imgs[ids]).float()[:, None]
            rows = (
                F.interpolate(
                    src, (16, 16), mode="bilinear", align_corners=False, antialias=True
                )
                .round()
                .byte()
                .numpy()[:, 0]
            )
            count = 0
            for row in rows:
                key = min(row.tobytes(), row[:, ::-1].tobytes())
                if key in seen:
                    continue
                seen.add(key)
                chosen.append(row)
                count += 1
                if count == n:
                    break
            if count != n:
                raise ValueError("Insufficient distinct images")
        x = torch.from_numpy(np.stack(chosen)).float() / 127.5 - 1
        return x[..., None].repeat(1, 1, 1, 3), torch.eye(10).repeat_interleave(n, 0)

    return select("train", 500), select("t10k", 100)
