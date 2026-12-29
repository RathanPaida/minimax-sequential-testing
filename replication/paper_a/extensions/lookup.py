"""Report the exact one-time rejection probability of a certified terminal policy."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "runs/paper_a/extensions"


def lookup(counts, quota=15, deadline="3/4", monotone=True, loss="none", percent=0):
    if not counts or any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("nonnegative group counts required")
    robust = loss != "none"
    if not robust and percent != 0:
        raise ValueError("specify a loss mechanism")
    fn = "robust_certificates.json" if robust else "certificates.json"
    for entry in json.loads((OUT / fn).read_text()):
        if (quota, len(counts), Fraction(deadline), monotone) != (
            entry["q"],
            entry["cap"],
            Fraction(entry["deadline"]),
            entry["monotone"],
        ):
            continue
        if robust and (loss, percent) != (entry["kind"], entry["error"]):
            continue
        h = sum(i * x for i, x in enumerate(counts, 1))
        prob = (
            Fraction(0)
            if h >= quota
            else Fraction(entry["x"][entry["observations"].index(list(counts))])
        )
        return dict(
            reject_probability=str(prob),
            decimal=float(prob),
            maximin=entry["value"],
            worst_risk=entry["worst"],
        )
    raise ValueError("no tested certificate for this design")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "counts",
        type=int,
        nargs="+",
        help="Numbers of groups with exactly 1,2,...,cap clipped positive responses",
    )
    a.add_argument("--deadline", default="3/4")
    a.add_argument("--quota", default=15, type=int)
    a.add_argument("--free-shape", action="store_true")
    a.add_argument("--loss", choices=("none", "item", "group"), default="none")
    a.add_argument("--percent", type=int, default=0)
    z = a.parse_args()
    print(
        json.dumps(
            lookup(z.counts, z.quota, z.deadline, not z.free_shape, z.loss, z.percent)
        )
    )
