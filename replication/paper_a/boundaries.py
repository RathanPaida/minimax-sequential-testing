"""Integer calibration with and without replacement of tag slots. Counts have fixed outcomes."""

from math import comb, perm, prod, ceil
from itertools import product
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from panels import OUT
import pandas as pd

GRID = (2, 5, 10, 15)
DENSE = (8, 10, 12, 14, 16, 18)
EXTRA = ((15, 10, 1), (30, 20, 2), (25, 15, 3))


def split(q, c):
    if c == 1:
        yield (q,)
        return
    for n in range(q // c + 1):
        for row in split(q - c * n, c - 1):
            yield row + (n,)


def value(v):
    return sum((i + 1) * n for i, n in enumerate(v))


@lru_cache(None)
def make(q=15, c=2, grid=GRID, G=0):
    # In fixed-count sampling the relevant groups occupy distinct permutation positions.
    slots = G or 20
    ways = perm if G else pow
    pp = [x for x in split(q, c) if not G or sum(x) <= G]
    if not pp:
        raise ValueError("no feasible null")
    den = [ways(slots, sum(x)) for x in pp]
    states = [{(0,) * c: 1} for _ in pp]
    prev = 0
    cuts = []
    rows = []
    for index_late, t in enumerate(grid, 1):
        end = ceil(t * G / 20) if G else t
        accum = []
        nxt = []
        for z, p in enumerate(pp):
            v = defaultdict(int)
            for a, w in states[z].items():
                todo = tuple(i - j for i, j in zip(p, a))
                for dx in product(*(range(r + 1) for r in todo)):
                    f = ways(end - prev, sum(dx))
                    if f:
                        v[tuple(i + j for i, j in zip(a, dx))] += (
                            w * f * prod(comb(i, j) for i, j in zip(todo, dx))
                        )
            by = [0] * (q + 1)
            for key, wt in v.items():
                by[value(key)] += wt * ways(slots - end, sum(p) - sum(key))
            left = sum(by)
            risk = [den[z] - left]
            for n in by:
                left -= n
                risk.append(den[z] - left)
            accum.append(risk)
            nxt.append(v)

        def valid(b):
            return all(
                (20 * len(grid)) * r[b + 1] <= index_late * n
                for n, r in zip(den, accum)
            )

        b = -1
        while b + 1 < q and valid(b + 1):
            b += 1
        assert valid(b) and not valid(b + 1)
        risk = max(Fraction(r[b + 1], n) for n, r in zip(den, accum))
        rows.append(
            dict(
                q=q,
                cap=c,
                G=G,
                tag=t,
                end=end,
                cut=b,
                risk=float(risk),
                exact=str(risk),
            )
        )
        cuts.append(b)
        states = [{x: y for x, y in v.items() if value(x) > b} for v in nxt]
        prev = end
    return tuple(cuts), rows


@lru_cache(None)
def cs(G, m, s, d):
    """Empty intersection of multivariate PPR confidence set with feasible population totals."""
    u = s + d
    z = m - u
    if s + 2 * d >= 15:
        return False, False
    if z < 0 or m > G:
        raise ValueError("bad prefix")
    # Fix K nonzero groups. Conditional likelihood in number v of doubles is unimodal.
    best = 0
    for k in range(max(8, u), G - z + 1):
        lo = max(d, 15 - k)
        hi = k - s
        if lo > hi:
            continue
        v = min(hi, max(lo, d * (k + 1) // u if u else lo))
        best = max(best, comb(v, d) * comb(k - v, s) * comb(G - k, z))
    return tuple(
        comb(pr + z - 1, z) * comb(G, m) >= 20 * best * comb(pr + 2 + m - 1, m)
        for pr in (99, 1)
    )


if __name__ == "__main__":
    import json

    data = json.loads((OUT / "panels.json").read_text())
    rows = []
    for k, q, c in ((20, 15, 2),) + EXTRA:
        cut, r = make(q, c)
        print(q, c, cut, r[-1]["risk"], flush=True)
        rows.extend(r)
    cuts, r = make(15, 2, DENSE)
    print("dense", cuts, r[-1]["risk"], flush=True)
    rows.extend(r)
    for G in sorted({len(x["groups"]) for x in data}):
        if G >= 10:
            rows.extend(make(G=G)[1])
    pd.DataFrame(rows).to_csv(OUT / "boundaries.csv", index=False)
