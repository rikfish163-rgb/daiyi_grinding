"""Paths for the editable simulation project and its saved evidence."""

import shutil
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"


def snapshot_sources(destination):
    """Copy Python modules with their package paths for offline replay."""
    for source in SOURCE.rglob("*.py"):
        target = destination / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
