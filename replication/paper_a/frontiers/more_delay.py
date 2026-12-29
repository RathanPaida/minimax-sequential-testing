"""Rational lower/upper certificates for many-look composition and time mixtures."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from grid import Trial, OUT, F, sp
from optimal import probability

tests = [(5, 1), (5, 2), (8, 3), (10, 2), (15, 2)]


def rows(t):
    def probabilities(pop, ts):
        for n in pop:
            yield {
                j * t.n + i: a
                for j, p in enumerate(ts)
                for i, x in enumerate(t.states)
                if (a := probability(n, x, p))
            }

    risk = list(probabilities(t.hi, t.ts))
    alt = list(probabilities(t.states, t.ts))
    if t.mode == "composition":
        path = []
        for j, p in enumerate(t.ts):
            path += list(probabilities(t.states, [s / p for s in t.ts[: j + 1]]))
    else:
        path = [{i: F(1), t.m + i // t.n: F(-1)} for i in range(t.m)] + [
            {k: F(1) for k in range(t.m, t.d)}
        ]
    return risk, path, alt


def dot(a, x):
    return sum(z * x[j] for j, z in a.items())


def rat(v):
    return F(max(0, round(v * 10**12)), 10**12)


def certify(t, model, weight):
    risk, path, alt = model
    w = [1 - (1 - weight) * (p - t.ts[0]) / (t.ts[-1] - t.ts[0]) for p in t.ts]
    U = sp.vstack([t.rows, t.A, t.extend(-t.alt * np.repeat(list(map(float, w)), t.n))])
    rhs = np.r_[np.full(len(risk), 0.05), t.b, np.zeros(len(alt))]
    V = np.r_[np.zeros(len(risk) + len(path)), np.ones(len(alt))]
    ans = linprog(
        np.r_[np.zeros(t.d), -1.0],
        A_ub=sp.hstack((U, V[:, None])),
        b_ub=rhs,
        bounds=[(0, 1)] * t.d + [(None, None)],
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    assert ans.success, ans.message
    x = list(map(rat, ans.x[:-1]))
    if t.mode == "advance":
        x[t.m :] = [max(x[j * t.n : (j + 1) * t.n]) for j in range(len(w))]
    scale = max(F(1), max(dot(a, x) for a in risk) * 20, max(dot(a, x) for a in path))
    x = [v / scale for v in x]
    assert max(x) <= 1
    weighted = [a * w[j // t.n] for j, a in enumerate(x[: t.m])]
    lo = min(dot(a, weighted) for a in alt)
    ys = list(map(rat, -ans.ineqlin.marginals))
    den = sum(ys[-len(alt) :])
    ys = [b / den for b in ys]
    reduced = [F(0)] * t.d
    hi = F(0)
    for i, (row, y) in enumerate(zip(risk + path + alt, ys)):
        if not y:
            continue
        if i < len(risk):
            hi += y / 20
        elif i < len(risk) + len(path):
            hi += y * int(t.b[i - len(risk)])
        for j, z in row.items():
            reduced[j] += y * z * (-w[j // t.n] if i >= len(risk) + len(path) else 1)
    hi += sum(max(0, -a) for a in reduced)
    assert lo <= hi and hi - lo < F(1, 1000000), (float(lo), float(hi))
    summary = dict(
        q=t.q,
        cap=t.c,
        grid="-".join(map(str, t.grid)),
        weight=float(weight),
        mode=t.mode,
        value=float(lo),
        upper=float(hi),
        gap=float(hi - lo),
    )
    return summary, dict(
        **summary,
        primal=list(map(str, x)),
        dual={i: str(b) for i, b in enumerate(ys) if b},
        lower_exact=str(lo),
        upper_exact=str(hi),
    )


def run():
    results = []
    certs = []
    for grid in [(10, 15), (10, 12, 15), (10, 15, 17, 18, 19)]:
        for q, c in tests:
            for mode in ["composition", "advance"]:
                t = Trial(grid, mode, q, c)
                model = rows(t)
                for w in [50, 75, 80, 85, 90, 100]:
                    a, b = certify(t, model, F(w, 100))
                    results.append(a)
                    certs.append(b)
            print(grid, q, c, max(x["gap"] for x in results), flush=True)
            pd.DataFrame(results).to_csv(OUT / "extended_delay.csv", index=False)
            (OUT / "extended_bounds.json").write_text(json.dumps(certs, indent=1))


if __name__ == "__main__":
    run()
