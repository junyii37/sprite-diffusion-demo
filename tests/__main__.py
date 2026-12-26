"""Run the offline model, prediction and attribution checks from the repository root."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from sprite_diffusion.paths import RESULTS


def main():
    for name in ("baseline", "nodes", "replication", "quality"):
        subprocess.run([sys.executable, "-m", f"tests.{name}"], check=True)

    # The analysis writes tables. Rebuild in isolation to keep the archive intact.
    with TemporaryDirectory() as folder:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sprite_diffusion.analysis.attribution",
                "--out",
                folder,
            ],
            check=True,
        )
        for table in (RESULTS / "attribution").iterdir():
            if table.suffix not in {".csv", ".tex"}:
                continue
            if table.read_bytes() != (Path(folder) / table.name).read_bytes():
                raise ValueError(f"Rebuilt table differs from {table.name}")
    print("All offline checks passed.")


if __name__ == "__main__":
    main()
