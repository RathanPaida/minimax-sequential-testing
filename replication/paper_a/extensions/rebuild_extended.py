"""Run the extension, optionally refreshing the original analysis first."""

from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
paper = here.parents[1] / "paper"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", action="store_true", help="also run the baseline replay"
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="also rebuild the baseline from the two public archives",
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONHASHSEED="0",
        MPLBACKEND="Agg",
    )
    if args.base or args.raw:
        subprocess.run(
            [sys.executable, str(here.parent / "rebuild.py")]
            + (["--raw"] if args.raw else []),
            check=True,
            env=env,
        )
        target = paper / "ieee_composition_extended"
        target.mkdir(parents=True, exist_ok=True)
        for name in [
            "sensitivity.tex",
            "controls.tex",
            "transfer.tex",
            "certificate.tex",
            "frontier.pdf",
            "plates.pdf",
        ]:
            shutil.copyfile(paper / "ieee_composition" / name, target / name)
    for name in [
        "optimal",
        "certify",
        "census",
        "schedules",
        "errors",
        "tests",
        "exhibits",
    ]:
        print("Running", name, flush=True)
        subprocess.run(
            [sys.executable, str(here / (name + ".py"))], check=True, env=env
        )
