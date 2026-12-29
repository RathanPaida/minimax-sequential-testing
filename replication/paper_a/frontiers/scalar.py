"""Column generation over all scalar path rules, using tree recursion for pricing."""

import numpy as np
from scipy.optimize import linprog
from grid import Trial


class Trees(Trial):
    def __init__(self, g):
        super().__init__(g, "scalar")
        self.PT = -self.E[:, self.m :]
        self.parents = [None] * len(g)
        for j in range(1, len(g)):
            prev = {h: i for i, h in enumerate(self.paths[j - 1])}
            self.parents[j] = np.array([prev[h[:-1]] for h in self.paths[j]])
        self.edges = np.cumsum([len(p) for p in self.paths])
        self.reset_pool()

    def reset_pool(self):
        self.cols = np.zeros((self.m, 0))
        self.codes = []
        for j in range(len(self.grid)):
            self.price(
                np.repeat((np.arange(len(self.grid)) == j) * 2.0 - 1.0, self.n), -1
            )

    def price(self, v, floor, eps=3e-8):
        # Linear reward of setting each cumulative path probability to one.
        r = np.split(self.PT.T @ v, self.edges[:-1])
        on = [0] * len(r)
        for j in range(len(r) - 1, -1, -1):
            on[j] = r[j] > 0
            if j:
                # choosing a node forces every descendant, hence include negatives
                r[j - 1] += np.bincount(
                    self.parents[j],
                    weights=np.minimum(r[j], 0),
                    minlength=len(r[j - 1]),
                )
        for j in range(1, len(on)):
            on[j] |= on[j - 1][self.parents[j]]
        bits = np.concatenate(on)
        col = self.PT @ bits
        gain = v @ col - floor
        if gain > eps:
            self.cols = np.column_stack((self.cols, col))
            self.codes.append(np.packbits(bits))
        return gain

    def fit(self, obj, eq=None, ub=None):
        eq = eq or []
        ub = ub or []
        for _ in range(1200):
            pick = sorted(self.cache)
            R = np.vstack([self.risk[pick]] + [a for a, b in ub])
            b = np.r_[np.full(len(pick), 0.05 - 5e-9), [b for a, b in ub], 1.0]
            B = np.array([a for a, b in eq])
            ret = linprog(
                -(obj @ self.cols),
                A_ub=np.vstack((R @ self.cols, np.ones(self.cols.shape[1]))),
                b_ub=b,
                A_eq=B @ self.cols if eq else None,
                b_eq=[b for a, b in eq] if eq else None,
                method="highs-ds",
                options={
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
            if ret.status == 2:
                return None
            assert ret.success, ret.message
            x = self.cols @ ret.x
            bad = np.flatnonzero(self.risk @ x > 0.05)
            if len(bad):
                self.cache.update(bad)
                continue
            v = obj + ret.ineqlin.marginals[:-1] @ R
            if eq:
                v += ret.eqlin.marginals @ B
            gap = self.price(v, -ret.ineqlin.marginals[-1])
            if gap <= 3e-8:
                self.gap = gap
                self.mixture = ret.x
                assert all(abs(a @ x - b) < 2e-7 for a, b in eq)
                return x
        raise RuntimeError("pricing stalled")


if __name__ == "__main__":
    import time

    for g in [(10, 15), (10, 15, 17, 19), (10, 15, 17, 18, 19)]:
        tic = time.time()
        tr = Trees(g)
        tr.archive()
        p, s, r = tr.metrics(tr.cast)
        tr.fit(s, [(r, 0.345)])
        x = tr.fit(p, [(r, 0.345), (s, 15)])
        print(g, p @ x, tr.gap, len(tr.codes), time.time() - tic, flush=True)
