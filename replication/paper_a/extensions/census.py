"""Pointwise census envelope, including verification of sharpness and a strict-gap example."""

from fractions import Fraction as F
from math import comb
from functools import lru_cache
from pathlib import Path
import csv

OUT = Path(__file__).resolve().parents[2] / "runs/paper_a/extensions"


@lru_cache(None)
def sharp(z, m, p=F(3, 4)):
    budget = F(1, 20)
    power = F(0)
    decision = []
    for u in range(z + 1):
        w = F(comb(u, m), comb(z, m))
        mass = comb(z, u) * (1 - p) ** u * p ** (z - u)
        added = min(budget / w, mass) if w else mass
        power += added
        budget -= added * w
        decision.append(added / mass)
    return power, decision


def check():
    # For every subset of affected groups, sum over all possible unseen subsets.
    n = 0
    for z in range(1, 8):
        masks = range(1 << z)
        for m in range(1, z + 1):
            for p in [F(1, 2), F(3, 4), F(9, 10)]:
                power, prob = sharp(z, m, p)
                base = [
                    (1 - p) ** u.bit_count()
                    * p ** (z - u.bit_count())
                    * prob[u.bit_count()]
                    for u in masks
                ]
                assert sum(base) == power
                for r in masks:
                    if r.bit_count() < m:
                        continue
                    value = sum(base[u] for u in masks if (u & r) == r)
                    assert value <= F(1, 20)
                    if r.bit_count() == m:
                        assert value == min(F(1, 20), (1 - p) ** m)
                    n += 1
    # Reference H=0, q=1, two unit groups. Ignoring one possible repair is loose.
    a = sharp(1, 1)[0]
    b = sharp(2, 1)[0]
    assert a == F(4, 5) and b == F(53, 80)
    print("Explicit repair constraints checked", n)


if __name__ == "__main__":
    check()
    rows = []
    for z in [1, 2, 5, 10, 25, 50, 100, 150, 200]:
        for m in range(1, min(z, 3) + 1):
            for t in (10, 12, 14, 15, 16, 17, 18, 19):
                val, rule = sharp(z, m, F(t, 20))
                end = max(i for i, r in enumerate(rule) if r)
                rows.append(
                    dict(
                        Z=z,
                        m=m,
                        deadline=t / 20,
                        value=float(val),
                        exact=str(val),
                        last_u=end,
                        coin=str(rule[end]),
                    )
                )
    with (OUT / "census.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print([(z, float(sharp(z, 1)[0])) for z in [1, 2, 5, 10, 100, 200]])
