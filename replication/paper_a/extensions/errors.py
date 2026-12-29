"""Known bounds on errors: conservative envelope and robust monotone LP.
Only the scarcity decision is replayed. Archive labels are pseudo-truth.
"""

import json
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import pandas as pd
from optimal import OUT, solve, probability, binom
from schedules import tables
from replay import exact
from collections import defaultdict


@lru_cache(None)
def degrade(s, d, e, kind):
    # Conditional on complete inspection, each positive group thins independently.
    a = defaultdict(F)
    for i in range(s + 1):
        for j in range(d + 1):
            if kind == "group":
                a[i, j] += binom(s, i, 1 - e) * binom(d, j, 1 - e)
            else:
                for k in range(d - j + 1):
                    a[i + k, j] += (
                        binom(s, i, 1 - e)
                        * binom(d, j, (1 - e) ** 2)
                        * binom(d - j, k, 2 * (1 - e) / (2 - e))
                    )
    assert sum(a.values()) == 1
    return a


def raw_law(kind, e):
    def kernel(n, x, p):
        return sum(z * probability(a, x, p) for a, z in degrade(*n, e, kind).items())

    return kernel


def slow(n, kind, e, p):
    # Independent check by multiplying per-group observation polynomials.
    z = {(0, 0): F(1)}
    for h, m in enumerate(n, 1):
        if h == 1:
            b, c = p * (1 - e), F(0)
        elif kind == "group":
            b, c = F(0), p * (1 - e)
        else:
            b, c = p * 2 * e * (1 - e), p * (1 - e) ** 2
        for _ in range(m):
            w = defaultdict(F)
            for (i, j), x in z.items():
                w[i, j] += x * (1 - b - c)
                w[i + 1, j] += x * b
                w[i, j + 1] += x * c
            z = w
    return z


def matrix(cert):
    m = np.zeros((16, 16))
    for (s, d), val in zip(cert["observations"], cert["x"]):
        m[s, d] = float(F(val))
    return m


P = F(3, 4)


def fit():
    from certify import verify

    certs = []
    rows = []
    for kind in ["item", "group"]:
        for percent in [5, 10, 20]:
            e = F(percent, 100)
            law = raw_law(kind, e)
            entry, cert = solve(15, 2, P, True, law)
            cert.update(kind=kind, error=percent)
            certs.append(cert)
            risks = []
            for d in range(8):
                n = (15 - 2 * d, d)
                risks.append(
                    sum(
                        w * exact(*x, "maximin")
                        for x, w in degrade(*n, e, kind).items()
                    )
                )

            def columns(n, obs):
                mass = slow(n, kind, e, P)
                return [mass.get(a, F(0)) for a in obs]

            verify(cert, columns)
            rows.append(
                dict(
                    kind=kind,
                    error=percent,
                    worst_M=float(max(risks)),
                    worst_exact=str(max(risks)),
                    worst_d=risks.index(max(risks)),
                    guard_factor=float(min(F(1), F(1, 20) / max(risks))),
                    robust_value=entry["power"],
                )
            )
    (OUT / "robust_certificates.json").write_text(json.dumps(certs, indent=1))
    pd.DataFrame(rows).to_csv(OUT / "error_bounds.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="worst_exact"))
    return {(c["kind"], c["error"]): matrix(c) for c in certs}


def run(reps=512):
    fitted = fit()
    nominal = tables()["mon75"]
    records = []
    for i, panel in enumerate(json.loads((OUT.parent / "panels.json").read_text())):
        rng = np.random.default_rng(112330 + i)
        sizes, pos = np.array(panel["groups"]).T
        tags = rng.integers(1, 21, size=(reps, len(pos)))
        H = np.minimum(pos, 2).sum()
        for kind, error, fp in [
            ("clean", 0, 0),
            ("item", 5, 0),
            ("item", 10, 0),
            ("item", 20, 0),
            ("group", 5, 0),
            ("group", 10, 0),
            ("group", 20, 0),
            ("item", 0, 1),
            ("item", 10, 1),
        ]:
            lost = (
                rng.binomial(pos, error / 100, size=tags.shape) if kind == "item" else 0
            )
            bad = (rng.random(tags.shape) < error / 100) if kind == "group" else False
            found = (pos - lost) * np.logical_not(bad) + rng.binomial(
                sizes - pos, fp / 100, size=tags.shape
            )

            def outcome(v):
                def seen(t):
                    s = ((v == 1) & (tags <= t)).sum(axis=1)
                    d = ((v >= 2) & (tags <= t)).sum(axis=1)
                    return s, d

                a, b = seen(10)
                s, d = seen(15)
                first = ((b == 0) & (a <= 3)) | ((b == 1) & (a == 0))
                last = (
                    ((d == 0) & (s <= 7))
                    | ((d == 1) & (s <= 4))
                    | ((d == 2) & (s <= 2))
                )
                return (first | last).mean(), s.clip(max=15), d.clip(max=15)

            m, s, d = outcome(found)
            impute = np.nan
            if error and not fp:
                # Treat the same losses as explicitly marked missing, also mask negatives.
                upper = (
                    np.where(bad, sizes, pos)
                    if kind == "group"
                    else pos + rng.binomial(sizes - pos, error / 100, size=tags.shape)
                )
                impute = outcome(upper)[0]
            fitted_table = fitted.get((kind, error), nominal)
            records.append(
                dict(
                    source=panel["source"],
                    task=panel["task"],
                    panel=panel["panel"],
                    H=H,
                    kind=kind,
                    loss=error,
                    fp=fp,
                    M=m,
                    missing_upper=impute,
                    R=nominal[s, d].mean(),
                    guarded_R=fitted_table[s, d].mean(),
                )
            )
    df = pd.DataFrame(records)
    rows = []
    for (src, k, e, fp), v in df.groupby(["source", "kind", "loss", "fp"]):
        for label, cond in [
            ("feasible", v.H >= 15),
            ("at_null", v.H == 15),
            ("near", v.H.between(10, 14)),
            ("infeasible", v.H < 15),
        ]:
            part = v[cond]
            rows.append(
                dict(
                    source=src,
                    kind=k,
                    loss=e,
                    fp=fp,
                    subset=label,
                    n=len(part),
                    **part[["M", "missing_upper", "R", "guarded_R"]].mean().to_dict(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "errors.csv", index=False)


if __name__ == "__main__":
    run()
