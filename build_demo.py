"""Export both CPU checkpoints as a single self-contained offline HTML file."""

import argparse
import base64
import json
from pathlib import Path

from sample import load


def export_model(path, expected):
    model = load(path)
    if model.schedule_name != expected:
        raise ValueError(f"Expected a {expected} checkpoint at {path}")
    return {
        name: base64.b64encode(value.numpy().astype("<f4").tobytes()).decode("ascii")
        for name, value in model.state_dict().items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cosine", default="results/model.pt")
    parser.add_argument("--linear", default="results/linear-variance/model.pt")
    parser.add_argument("--out", type=Path, default=Path("Sprite-Demo.html"))
    args = parser.parse_args()
    src = Path(__file__).parent / "web"
    template = (src / "index.html").read_text(encoding="utf-8")
    weights = {
        "cosine": export_model(args.cosine, "cosine"),
        "linear-variance": export_model(args.linear, "linear-variance"),
    }
    html = template.replace(
        "/* INFERENCE */", (src / "inference.js").read_text(encoding="utf-8")
    )
    args.out.write_text(
        html.replace("/* WEIGHTS */", json.dumps(weights)), encoding="utf-8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
