"""Rebuild the new results. No network access unless --raw is requested."""

from pathlib import Path
import argparse
import subprocess
import os
import sys

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        action="store_true",
        help="also reconstruct external aggregates from the public releases",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="use supplied frontier, holdout and delay outputs",
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONHASHSEED="0",
        MPLBACKEND="Agg",
    )
    order = ["structure", "external"]
    if not args.quick:
        order += ["more_delay", "transfer", "envelope"]
    for script in order + ["plots", "verify"]:
        print("Running", script, flush=True)
        cmd = [sys.executable, str(HERE / (script + ".py"))]
        if script == "external" and args.raw:
            cmd.append("--raw")
        subprocess.run(cmd, env=env, check=True)
