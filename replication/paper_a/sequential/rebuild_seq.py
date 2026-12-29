"""Reproduce the sequential analyses using the supplied aggregate inputs."""

from pathlib import Path
import os
import sys
import subprocess
import argparse
import shutil

here = Path(__file__).resolve().parent
root = here.parents[1]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--kinase",
        action="store_true",
        help="rebuild kinase panels from the separate archive",
    )
    ap.add_argument(
        "--base",
        action="store_true",
        help="rerun prior analyses on public aggregate inputs",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="also reconstruct the panels from public data",
    )
    args = ap.parse_args()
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
    if args.base or args.raw:
        subprocess.run(
            [
                sys.executable,
                str(here.parent / "extensions/rebuild_extended.py"),
                "--raw" if args.raw else "--base",
            ],
            env=env,
            check=True,
        )
        dest = root / "paper/ieee_sequential"
        dest.mkdir(exist_ok=True, parents=True)
        for name in [
            "games.tex",
            "grid_table.tex",
            "deadlines.tex",
            "stress_table.tex",
            "sensitivity.tex",
            "controls.tex",
            "certificate.tex",
            "transfer.tex",
            "plates.pdf",
            "stress.pdf",
            "frontier.pdf",
        ]:
            shutil.copyfile(
                root / "paper/ieee_composition_extended" / name, dest / name
            )
    for script in (["panels_seq"] if args.kinase else []) + [
        "delay",
        "matched",
        "verify_seq",
        "exhibits_seq",
    ]:
        print("Running", script, flush=True)
        subprocess.run(
            [sys.executable, str(here / (script + ".py"))], env=env, check=True
        )
