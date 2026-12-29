"""Fixed-cap, fixed-deadline structural bounds. Verify both sides independently."""

import numpy as np
import pandas as pd
from scipy.stats import binom, norm
from grid import OUT
from fractions import Fraction as F
from math import comb


def simple(q, p, alpha=0.05):
    k = int(binom.ppf(alpha, q, p))
    rho = (alpha - binom.cdf(k - 1, q, p)) / binom.pmf(k, q, p)
    assert -1e-8 <= rho <= 1 + 1e-8
    return binom.cdf(k - 1, q - 1, p) + rho * binom.pmf(k, q - 1, p)


def interval(q, c, p):
    r = -np.expm1(np.log1p(-p) / min(q, c))
    return simple(q, r), simple(q, p)


def verify():
    df = pd.read_csv(OUT.parent / "extensions/optima.csv")
    for z in df.itertuples():
        if z.monotone:
            continue
        lower, u = interval(z.q, z.cap, float(F(z.deadline)))
        assert lower - 1e-10 <= z.power <= u + 1e-10
        if z.cap == 1:
            assert abs(z.power - u) < 1e-10
    for c in range(1, 6):
        r = F(1, 4)
        p = 1 - (1 - r) ** c
        for i in range(1, c + 1):
            vals = [F(comb(i, j)) * r**j * (1 - r) ** (i - j) for j in range(i + 1)]
            inside = [(vals[0] - (1 - p)) / p] + [z / p for z in vals[1:]]
            assert min(inside) >= 0 and sum(inside) == 1
            assert [
                p * x + ((1 - p) if not j else 0) for j, x in enumerate(inside)
            ] == vals
    rows = []
    for c in (1, 2, 3, 5):
        for p in (0.5, 0.75, 0.9, 0.95):
            for q in (1, 5, 10, 15, 20, 50, 100, 200, 500, 1000, 10000, 100000):
                lower, u = interval(q, c, p)
                assert 0.05 - 1e-9 <= lower <= u + 1e-8
                r = 1 - (1 - p) ** (1 / c)

                def fun(t):
                    return norm.pdf(norm.ppf(0.05)) * np.sqrt(t / (1 - t))

                rows.append(
                    dict(
                        q=q,
                        c=c,
                        p=p,
                        lower=lower,
                        upper=u,
                        low_scaled=(lower - 0.05) * np.sqrt(q),
                        high_scaled=(u - 0.05) * np.sqrt(q),
                        low_limit=fun(r),
                        high_limit=fun(p),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "bounds.csv", index=False)
    print(
        "Certified deadline comparisons passed, bounds for q=15, c=2",
        interval(15, 2, 0.75),
    )


if __name__ == "__main__":
    verify()
