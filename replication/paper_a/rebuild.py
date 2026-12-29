"""Reproduce the public study. Download the archives only with --raw."""

from pathlib import Path
import subprocess
import sys
import os

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    targets = []
    if "--raw" in sys.argv:
        targets += ["panels"]
    targets += [
        "frontier",
        "boundaries",
        "replay",
        "summarize",
        "tables",
        "plots",
        "verify",
        "check_cli",
    ]
    if "--kinase" in sys.argv:
        targets += ["neighbors"]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
    )
    for name in targets:
        print("Running", name, flush=True)
        subprocess.run(
            [sys.executable, str(HERE / (name + ".py"))], check=True, env=env
        )
