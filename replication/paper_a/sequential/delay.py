"""Two-look sequential maximin tests. Recheck rational feasible lower and upper bounds."""

import json
import sys
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from panels_seq import ROOT, OUT

sys.path.insert(0, str(ROOT / "paper_a/extensions"))
from optimal import probability, small, total, null  # noqa: E402

q = 15
alpha = F(1, 20)
times = (F(1, 2), F(3, 4))
states = list(small(q, 2))
feasible = list(null(q, 2, times[0]))


@lru_cache(None)
def thinning(x):
    return {i: w for i, y in enumerate(states) if (w := probability(x, y, F(2, 3)))}


def dots(row, v):
    return sum(a * v[j] for j, a in row.items())


class Game:
    def __init__(self, mode):
        self.mode = mode
        assert mode in ("scalar", "composition", "advance")
        self.early = states if mode != "scalar" else list(range(q))
        self.late = (
            states
            if mode != "scalar"
            else [(h, k) for k in range(q) for h in range(k + 1)]
        )
        self.m = len(self.early)
        self.dim = self.m + len(self.late)
        self.path = []
        for j, x in enumerate(self.late):
            if mode == "advance":
                self.path.extend({i: F(1), self.m + j: F(1)} for i in range(self.m))
                continue
            d = thinning(x).copy() if mode == "composition" else {x[0]: F(1)}
            d[self.m + j] = F(1)
            self.path.append(d)
        self.risk = [self.law(n) for n in feasible]
        self.power = [self.law(n) for n in states]
        self.U = np.array([self.dense(r) for r in self.risk + self.path])
        self.b = np.array([float(alpha)] * len(self.risk) + [1.0] * len(self.path))

    def dense(self, row):
        a = np.zeros(self.dim)
        for i, v in row.items():
            a[i] = v
        return a

    def project(self, j, t):
        x = states[j]
        if self.mode != "scalar":
            return {j + t * self.m: F(1)}
        k = total(x)
        if not t:
            return {k: F(1)}
        d = {}
        for i, v in thinning(x).items():
            col = self.m + k * (k + 1) // 2 + total(states[i])
            d[col] = d.get(col, 0) + v
        return d

    def law(self, n):
        row = {}
        for t, p in enumerate(times):
            for j, x in enumerate(states):
                z = probability(n, x, p)
                if z:
                    for col, w in self.project(j, t).items():
                        row[col] = row.get(col, 0) + w * z
        return row

    def solve(self, weight):
        power = [
            {j: -v * (1 if j < self.m else weight) for j, v in r.items()}
            for r in self.power
        ]
        rows = self.risk + self.path + power
        A = np.zeros((len(rows), self.dim + 1))
        A[: len(self.b), :-1] = self.U
        A[len(self.b) :, :-1] = [self.dense(r) for r in power]
        A[len(self.b) :, -1] = 1
        b = np.r_[self.b, np.zeros(len(power))]
        result = linprog(
            [0] * self.dim + [-1],
            A_ub=A,
            b_ub=b,
            bounds=[(0, 1)] * self.dim + [(None, None)],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        assert result.success, result.message
        # Rationalize and contract uniformly. Only a valid policy and an upper bound are needed.
        v = [F(round(1e13 * max(0, min(1, z))), 10**13) for z in result.x[:-1]]
        scale = max(
            [F(1)]
            + [dots(r, v) / alpha for r in self.risk]
            + [dots(r, v) for r in self.path]
        )
        v = [x / scale for x in v]
        dual = [F(round(max(0, -y) * 1e13), 10**13) for y in result.ineqlin.marginals]
        mass = sum(dual[len(self.b) :])
        dual = [x / mass for x in dual]
        cert = dict(
            mode=self.mode,
            weight=str(weight),
            x=list(map(str, v)),
            dual=list(map(str, dual)),
        )
        return cert

    def verify(self, cert):
        w = F(cert["weight"])
        x = list(map(F, cert["x"]))
        y = list(map(F, cert["dual"]))
        assert self.mode == cert["mode"] and 0 <= w <= 1
        assert len(x) == self.dim and min(x) >= 0 and max(x) <= 1
        assert (
            len(y) == len(self.b) + len(states)
            and min(y) >= 0
            and sum(y[len(self.b) :]) == 1
        )
        risk = max(dots(r, x) for r in self.risk)
        assert risk <= alpha and max(dots(r, x) for r in self.path) <= 1
        credit = [a if j < self.m else w * a for j, a in enumerate(x)]
        val = min(dots(r, credit) for r in self.power)
        loss = [F(0)] * self.dim
        for cost, r in zip(y, self.risk + self.path):
            if cost:
                for j, a in r.items():
                    loss[j] += cost * a
        for cost, r in zip(y[len(self.b) :], self.power):
            if cost:
                for j, a in r.items():
                    loss[j] -= cost * a * (1 if j < self.m else w)
        upper = (
            sum(y[: len(self.risk)]) * alpha
            + sum(y[len(self.risk) : len(self.b)])
            + sum(max(0, -z) for z in loss)
        )
        assert 0 <= upper - val < F(1, 10000000), (float(upper), float(val))
        return dict(
            mode=self.mode,
            weight=float(w),
            value=float(val),
            upper=float(upper),
            gap=float(upper - val),
            risk=float(risk),
            gain=float(val - alpha),
            minimum_detection=float(min(dots(r, x) for r in self.power)),
        )


def main():
    certs = []
    rows = []
    for mode in ["scalar", "composition", "advance"]:
        game = Game(mode)
        for w in [0, 50, 75, 80, 85, 90, 95, 100]:
            cert = game.solve(F(w, 100))
            rows.append(game.verify(cert))
            certs.append(cert)
    df = pd.DataFrame(rows)
    print(df.round(8).to_string(index=False))
    df.to_csv(OUT / "delay.csv", index=False)
    (OUT / "delay_certificates.json").write_text(json.dumps(certs, indent=1))


if __name__ == "__main__":
    main()
