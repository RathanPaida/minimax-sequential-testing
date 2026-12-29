"""Finite games for group-tag quota testing. A numerical basis is accepted only after an exact primal and dual check."""

import json
from pathlib import Path
from itertools import product
from math import comb, ceil, prod
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sympy import Matrix, Rational

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/paper_a/extensions"
OUT.mkdir(exist_ok=True, parents=True)


def total(x):
    return sum(i * j for i, j in enumerate(x, 1))


def small(q, c):
    if not c:
        yield ()
        return
    for i in range((q - 1) // c + 1):
        for tail in small(q - i * c, c - 1):
            yield tail + (i,)


def null(q, c, p):
    # If n_i exceeds its bound, decreasing it preserves the null and increases
    # the likelihood of every observable rejection cell.
    top = [max(ceil(F(q, i)), ceil(((q - 1) // i) / p)) for i in range(1, c + 1)]
    for x in product(*(range(n + 1) for n in top)):
        if total(x) >= q:
            yield x


@lru_cache(None)
def binom(n, k, p):
    return F(comb(n, k)) * p**k * (1 - p) ** (n - k) if k <= n else F(0)


def probability(n, x, p):
    if any(i > j for i, j in zip(x, n)):
        return F(0)
    return prod(binom(i, j, p) for i, j in zip(n, x))


def model(q, c, p, mono, kernel=probability):
    obs = list(small(q, c))
    lo = [x for x in obs if not mono or total(x) == q - 1]
    hi = [n for n in null(q, c, p) if not mono or total(n) == q]
    # Store sparse rows A r + v_tag * V <= b and metadata.
    rows = []
    for k, group in enumerate((hi, lo)):
        for n in group:
            law = probability if k else kernel
            row = {
                j: z * (-1 if k else 1)
                for j, x in enumerate(obs)
                if (z := law(n, x, p))
            }
            if k:
                row[len(obs)] = F(1)
            rows.append((row, F(0) if k else F(1, 20), ("power" if k else "risk", n)))
    if mono:
        ids = {x: i for i, x in enumerate(obs)}
        for i, x in enumerate(obs):
            if total(x) == q - 1:
                continue
            for j in range(c):
                if j and not x[j - 1]:
                    continue
                y = list(x)
                y[j] += 1
                if j:
                    y[j - 1] -= 1
                rows.append(
                    (
                        {i: F(-1), ids[tuple(y)]: F(1)},
                        F(0),
                        ("order", (i, ids[tuple(y)])),
                    )
                )
    return obs, rows


def check(obs, rows, X, Y):
    N = len(obs)
    assert len(X) == N + 1 and all(0 <= v <= 1 for v in X)
    assert all(0 <= i < len(rows) and w >= 0 for i, w in Y.items())
    slack = [b - sum(X[j] * v for j, v in r.items()) for r, b, _ in rows]
    assert min(slack) >= 0, min(slack)
    prices = [F(0)] * (N + 1)
    upper = F(0)
    for i, w in Y.items():
        r, b, _ = rows[i]
        upper += w * b
        for j, v in r.items():
            prices[j] += v * w
    assert prices[-1] == 1
    upper += sum(max(0, -v) for v in prices[:-1])
    assert upper == X[-1], (float(upper), float(X[-1]))
    return max(b - u for u, (_, b, (tag, _)) in zip(slack, rows) if tag == "risk")


def solve(q, c, p, mono, kernel=probability):
    obs, rows = model(q, c, p, mono, kernel)
    N = len(obs)
    A = np.zeros((len(rows), N + 1))
    b = np.zeros(len(rows))
    for i, (r, lim, _) in enumerate(rows):
        b[i] = lim
        for j, w in r.items():
            A[i, j] = w
    scale = 65536 if p > F(9, 10) else 1
    ret = linprog(
        [0] * N + [-scale],
        A_ub=A * scale,
        b_ub=b * scale,
        bounds=[(0, 1)] * N + [(None, None)],
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if not ret.success:
        raise RuntimeError(ret.message)
    # Recover a square basis, including slack degeneracy if needed.
    active = np.flatnonzero(-ret.ineqlin.marginals > 1e-11).tolist()
    free = np.flatnonzero((ret.x[:-1] > 1e-10) & (ret.x[:-1] < 1 - 1e-10)).tolist() + [
        N
    ]
    from scipy.linalg import qr

    # At a degenerate vertex independently choose spanning rows and columns
    # for the primal and dual, then check against every original inequality.
    def pivots(matrix):
        return qr(matrix, mode="economic", pivoting=True)[2][: matrix.shape[0]]

    tight = np.flatnonzero(ret.ineqlin.residual < 1e-9)
    used = tight[pivots(A[np.ix_(tight, free)].T)]
    zeros = np.flatnonzero(abs(ret.lower.marginals + ret.upper.marginals) < 1e-9)
    dualcols = zeros[pivots(A[np.ix_(active, zeros)])]
    X = [F(round(v)) for v in ret.x]
    for j in free:
        X[j] = F(0)
    mat = Matrix([[Rational(rows[i][0].get(j, 0)) for j in free] for i in used])
    rhs = Matrix(
        [
            Rational(rows[i][1] - sum(X[j] * v for j, v in rows[i][0].items()))
            for i in used
        ]
    )
    for j, v in zip(free, mat.inv() * rhs):
        X[j] = F(v)
    dual = Matrix([[Rational(rows[i][0].get(j, 0)) for i in active] for j in dualcols])
    Y = {
        i: F(v)
        for i, v in zip(active, dual.inv() * Matrix([int(j == N) for j in dualcols]))
        if v
    }
    worst = check(obs, rows, X, Y)
    entry = dict(
        q=q,
        cap=c,
        deadline=str(p),
        monotone=mono,
        states=N,
        rows=len(rows),
        worst=str(worst),
        value=str(X[-1]),
        power=float(X[-1]),
    )
    cert = dict(
        **entry,
        x=[str(v) for v in X],
        y={str(i): str(v) for i, v in Y.items()},
        observations=obs,
    )
    print(q, c, str(p), mono, len(free), float(X[-1]), float(worst), flush=True)
    return entry, cert


if __name__ == "__main__":
    results = []
    certs = []
    for q, c, t in [(15, 2, k) for k in (10, 12, 14, 15, 16, 17, 18, 19)] + [
        (q, c, 15)
        for q, c in [(1, 1), (5, 2), (10, 1), (10, 2), (12, 3), (15, 3), (20, 2)]
    ]:
        for mono in (True, False):
            entry, cert = solve(q, c, F(t, 20), mono)
            certs.append(cert)
            results.append(entry)
            (OUT / "certificates.json").write_text(json.dumps(certs, indent=1))
            pd.DataFrame(results).to_csv(OUT / "optima.csv", index=False)
