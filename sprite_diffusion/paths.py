"""Locations of the checked-in artifacts, independent of the working directory."""

from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
BASELINE = RESULTS / "baseline"
