"""Independent terminal, perturbation and replay invariants."""

from fractions import Fraction as F
from itertools import product
from math import comb
import json
import pandas as pd
from optimal import OUT, small, probability, total, solve
from certify import verify
from lookup import lookup
from census import sharp
from errors import slow
from replay import exact


def run():
    certificates = json.loads((OUT / "certificates.json").read_text())
    vm = F(40416901, 501432320)
    va = F(325750969, 4034232320)
    assert F(lookup([0, 0])["maximin"]) == vm
    assert F(lookup([0, 0], monotone=False)["maximin"]) == va
    assert F(lookup([7, 0], monotone=False)["reject_probability"]) == 0
    assert F(lookup([8, 0], monotone=False)["reject_probability"]) > F(4, 5)
    assert F(lookup([9, 3])["reject_probability"]) == 0
    for e in certificates:
        if e["q"] == 1:
            assert F(e["value"]) == F(1, 5)
    # Check the null truncation beyond the optimized boxes, including nonmonotone tests.
    for q, c in [(3, 1), (4, 2), (6, 3)]:
        _, cert = solve(q, c, F(3, 4), False)
        verify(cert)
        obs = list(small(q, c))
        r = list(map(F, cert["x"]))
        for n in product(range(q + 4), repeat=c):
            if total(n) >= q:
                assert sum(u * probability(n, x, F(3, 4)) for u, x in zip(r, obs)) <= F(
                    1, 20
                )

    # Terminal sufficiency for M: independent thinning of observed groups
    # from three quarters back to one half gives the complete two-look power.
    def terminal(a, b):
        if (b == 0 and a <= 7) or (b == 1 and a <= 4) or (b == 2 and a <= 2):
            return F(1)
        return F(
            sum(
                comb(a, i) * comb(b, j) * 2 ** (i + j)
                for i in range(a + 1)
                for j in range(b + 1)
                if (j == 0 and i <= 3) or (j == 1 and i == 0)
            ),
            3 ** (a + b),
        )

    for h in range(16):
        for d in range(h // 2 + 1):
            s = h - 2 * d
            assert sum(
                probability((s, d), (a, b), F(3, 4)) * terminal(a, b)
                for a in range(s + 1)
                for b in range(d + 1)
            ) == exact(s, d, "maximin")
    assert 0.25464 < float(sharp(100, 1)[0]) < 0.25465
    for r in pd.read_csv(OUT / "error_bounds.csv").itertuples():

        def risk(s, d):
            vals = slow((s, d), r.kind, F(r.error, 100), F(1))
            return sum(m * exact(i, j, "maximin") for (i, j), m in vals.items())

        assert max(risk(15 - 2 * d, d) for d in range(8)) == F(r.worst_exact)
    x = pd.read_csv(OUT / "errors.csv")
    for key, g in x.groupby(["source", "subset"]):
        assert g.n.nunique() == 1 and len(g) == 9
        clean = g.loc[g.kind == "clean", "M"].item()
        assert (g.missing_upper.dropna() <= clean).all()
        assert (g[(g.fp == 0) & (g.loss > 0)].M >= clean).all()
    assert pd.read_csv(OUT / "grids.csv").risk.max() <= 0.05
    print("All extension invariants passed.")


if __name__ == "__main__":
    run()
