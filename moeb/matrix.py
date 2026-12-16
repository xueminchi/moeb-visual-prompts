"""Execute every supported pair in a clean process and verify prior results before resuming."""

import subprocess
import sys

from .config import STUDY
from .report import load
from .retrieval import require


def matrix(assets, output, full):
    stage = "full" if full else "pilot"
    for cell in sorted(STUDY["partitions"]):
        target = output / stage / (cell + ".npz")
        if target.exists():
            kind, _, _ = load(target, cell, False)
            require(kind == stage, "Unexpected run type")
            print(f"Reusing checked {stage} {cell}", flush=True)
            continue
        subprocess.run(
            [
                sys.executable,
                "-m",
                "moeb",
                "run",
                *cell.split("-"),
                "--assets",
                str(assets),
                "--output",
                str(output),
                *(["--full"] if full else []),
            ],
            check=True,
        )
