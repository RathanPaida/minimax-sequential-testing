"""Independent checks on design certificates, integer probabilities and simulated decisions."""

from math import comb
from fractions import Fraction
from itertools import product
import pandas as pd
from panels import check, OUT
from frontier import rates, compositions, valid, dominates
from boundaries import cs, make
from replay import exact, RULES


def bound(Z=100, m=1, alpha=Fraction(1, 20)):
    # Upper bound using only the final number U of uninspected zero groups.
    # Rearrange decision mass to the smallest weights first.
    remain = alpha
    power = Fraction()
    for u in range(Z + 1):
        mass = Fraction(comb(Z, u) * 3 ** (Z - u), 4**Z)
        weight = Fraction(comb(u, m), comb(Z, m))
        add = min(mass, remain / weight) if weight else mass
        power += add
        remain -= add * weight
    return power


def verify():
    check()
    assert make()[0] == (-1, -1, 2, 5)
    assert sum(comb(15, i) for i in range(5)) * 20 > 2**15
    assert sum(comb(15, i) * 3**i for i in range(9)) * 20 > 4**15
    assert 20 * 3**8 > 4**8
    count = 0
    for k, r in RULES.items():
        assert valid(r)
        for h in range(21):
            for s, d in compositions(h):
                _, n, z = rates(s, d, r)
                assert exact(s, d, k) == Fraction(n, z)
                count += 1
    r = RULES["maximin"]
    assert dominates(r, RULES["composition"]) and dominates(
        RULES["composition"], RULES["original"]
    )
    assert max(exact(s, d, "maximin") for s, d in compositions(15)) == Fraction(
        11919, 262144
    )
    assert min(exact(s, d, "maximin") for s, d in compositions(14)) == Fraction(
        244301, 4194304
    )
    assert exact(14, 0, "maximin") == Fraction(244301, 4194304)
    # Brute-force all possible populations for CS, including no observed hits.
    csn = 0
    for g in (15, 22, 35, 55):
        for m in (g // 4, g // 2, 3 * g // 4):
            for s in range(min(14, m) + 1):
                for d in range(min((14 - s) // 2, m - s) + 1):
                    z = m - s - d
                    best = max(
                        (
                            comb(i, s) * comb(j, d) * comb(g - i - j, z)
                            for i in range(g + 1)
                            for j in range(g - i + 1)
                            if i + 2 * j >= 15
                        ),
                        default=0,
                    )
                    for a, observed in zip((99, 1), cs(g, m, s, d)):
                        assert observed == (
                            comb(g, m) * comb(a + z - 1, z)
                            >= 20 * best * comb(a + m + 1, m)
                        )
                    csn += 1
    # Independent labeled assignment enumeration for cap one at G=6 and small tag grids.
    # Larger positive quota forces a nonempty rejection region.
    for G in (0, 8):
        cuts, rows = make(7, 1, (10, 15), G)
        for step, t in enumerate((10, 15)):
            if G:
                from itertools import combinations

                inputs = combinations(range(1, G + 1), 7)
                tags = [(4, 6)[i] for i in range(step + 1)]
            else:
                inputs = product(range(1, 5), repeat=7)
                tags = [(2, 3)[i] for i in range(step + 1)]
            hit = tot = 0
            for values in inputs:
                tot += 1
                hit += any(
                    sum(x <= tag for x in values) <= b for tag, b in zip(tags, cuts)
                )
            assert Fraction(hit, tot) == Fraction(rows[step]["exact"])
    # Fixed positive groups occupying distinct slots: independent multivariate first-hit counts.
    for G in (123, 140, 163):
        cuts, rows = make(G=G)
        assert cuts[:2] == (-1, -1)
        m, index_late = rows[2]["end"], rows[3]["end"]
        from math import perm

        def prob(s, d):
            from frontier import paths

            num = 0
            for a, b, u, v, _ in paths(s, d):
                if a + 2 * b <= cuts[2] or u + 2 * v <= cuts[3]:
                    num += (
                        comb(s, a)
                        * comb(d, b)
                        * comb(s - a, u - a)
                        * comb(d - b, v - b)
                        * perm(m, a + b)
                        * perm(index_late - m, u + v - a - b)
                        * perm(G - index_late, s + d - u - v)
                    )
            return Fraction(num, perm(G, s + d))

        assert max(prob(s, d) for s, d in compositions(15)) == Fraction(
            rows[-1]["exact"]
        )
    f = pd.read_csv(OUT / "frontier.csv")
    assert len(f) == 753 and f.maximal.sum() == 6 and f.efficient.sum() == 5
    a = pd.read_csv(OUT / "exact_panels.csv")
    assert len(a) == 1680 and not a.duplicated(["source", "task", "panel"]).any()
    assert (a["maximin"] >= a.composition).all() and (a.composition >= a.original).all()
    assert (a.loc[a.H >= 15, "maximin"] <= 0.05).all()
    b = pd.read_csv(OUT / "replay.csv")
    assert len(b) == 1680 * 14 and (b["size"] >= b.k).all()
    w = b.pivot(index=["source", "task", "panel"], columns="method", values="reject")
    assert (w.maximin == w.batched).all()
    assert (w.maximin >= w.composition).all() and (w.composition >= w.original).all()
    assert pd.read_csv(OUT / "validation.csv").delta.abs().max() < 0.005
    print(
        "Verified",
        count,
        "exact probabilities,",
        csn,
        "CS cells with two priors, tag and rank boundaries, 1680 linked panels and the maximin certificate.",
    )
    print("Last-look relaxation, 100 zero groups with one repair:", float(bound()))


if __name__ == "__main__":
    verify()
