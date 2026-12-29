"""Exact finite decision models with optional scalar-path projection. Numerical HiGHS solves."""

import sys
import json
from pathlib import Path
from itertools import combinations_with_replacement
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/paper_a/frontiers"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "paper_a/extensions"))
from optimal import small, null, total  # noqa:E402


def kernel(n, x, p):
    n = np.array(n, dtype=int)
    x = np.array(x, dtype=int)
    a = np.ones((len(n), len(x)))
    for j in range(n.shape[1]):
        tab = binom.pmf(
            np.arange(x[:, j].max() + 1),
            np.arange(n[:, j].max() + 1)[:, None],
            float(p),
        )
        a *= tab[n[:, j, None], x[:, j]]
    return a


@lru_cache(None)
def batches():
    source = []
    prefix = []
    n = []
    amounts = []
    for f in json.loads((OUT.parent / "panels.json").read_text()):
        size, obs = np.asarray(f["groups"]).T
        typ = obs.clip(max=2)
        n.append(np.bincount(typ, minlength=3)[1:])
        amounts.append(np.bincount(typ, weights=size, minlength=3))
        source.append(f["source"])
        prefix.append(f["task"].split("_")[0])
    return np.array(source), np.array(prefix), np.array(n), np.array(amounts)


def allocation(grid, states, q):
    # Given the terminal composition, assign iid arrival intervals among observed
    # groups. Polynomial convolution produces a distribution on total-count paths.
    prev = None
    lookup = {x: i for i, x in enumerate(states)}
    blocks = []
    paths = []
    links = []
    for j, t in enumerate(grid):
        current = list(combinations_with_replacement(range(q), j + 1))
        index = {h: i for i, h in enumerate(current)}
        if j:
            links.append(
                sp.csr_matrix(
                    (
                        np.ones(len(current)),
                        (np.arange(len(current)), [prev[h[:-1]] for h in current]),
                    ),
                    shape=(len(current), len(prev)),
                )
            )
        opts = np.diff([0] + list(grid[: j + 1])) / t
        rows = [None] * len(states)
        for i in sorted(range(len(states)), key=lambda i: total(states[i])):
            x = states[i]
            if not any(x):
                rows[i] = {(0,) * (j + 1): 1.0}
                continue
            kind = next(k for k, a in enumerate(x) if a)
            y = list(x)
            y[kind] -= 1
            accum = {}
            for h, v in rows[lookup[tuple(y)]].items():
                for b, w in enumerate(opts):
                    tail = h[:b] + tuple(a + kind + 1 for a in h[b:])
                    accum[tail] = accum.get(tail, 0.0) + v * w
            rows[i] = accum
        ix = []
        col = []
        val = []
        for i, row in enumerate(rows):
            for h, v in row.items():
                ix.append(i)
                col.append(index[h])
                val.append(v)
        M = sp.csr_matrix((val, (ix, col)), shape=(len(states), len(current)))
        assert np.max(abs(M.sum(axis=1) - 1)) < 1e-11
        blocks.append(M)
        paths.append(current)
        prev = index
    # Each variable is cumulative stop probability along a path. Require child>=parent.
    # Map increments to conditional first-stop mass given composition.
    D = sp.bmat(
        [
            [
                sp.eye(len(ps)) if j == k else -links[j - 1] if k == j - 1 else None
                for k in range(len(grid))
            ]
            for j, ps in enumerate(paths)
        ],
        format="csr",
    )
    return sp.block_diag(blocks, format="csr") @ D, -D[len(paths[0]) :], paths


class Trial:
    def __init__(self, grid, mode, q=15, c=2):
        self.mode = mode
        self.grid = tuple(grid)
        self.q = q
        self.c = c
        self.ts = [F(t, 20) for t in grid]
        self.states = list(small(q, c))
        self.n = len(self.states)
        self.m = self.n * len(grid)
        self.hi = list(null(q, c, self.ts[0]))
        self.risk = np.hstack([kernel(self.hi, self.states, p) for p in self.ts])
        self.alt = np.hstack([kernel(self.states, self.states, p) for p in self.ts])
        if mode == "composition":
            self.A = sp.bmat(
                [
                    [
                        sp.eye(self.n)
                        if i == j
                        else sp.csr_matrix(kernel(self.states, self.states, t / u))
                        if i < j
                        else None
                        for i, t in enumerate(self.ts)
                    ]
                    for j, u in enumerate(self.ts)
                ],
                format="csr",
            )
            self.b = np.ones(self.m)
            self.E = None
        elif mode == "advance":
            # common time mixture, per-state mass dominated by each time weight
            z = sp.kron(sp.eye(len(grid)), np.ones((self.n, 1)))
            self.A = sp.vstack(
                [
                    sp.hstack([sp.eye(self.m), -z]),
                    sp.csr_matrix([[0] * self.m + [1] * len(grid)]),
                ],
                format="csr",
            )
            self.b = np.r_[np.zeros(self.m), 1.0]
            self.E = None
        else:
            assert mode == "scalar"
            projection, links, self.paths = allocation(self.grid, self.states, q)
            self.A = sp.hstack(
                [sp.csr_matrix((links.shape[0], self.m)), links], format="csr"
            )
            self.b = np.zeros(links.shape[0])
            self.E = sp.hstack([sp.eye(self.m), -projection], format="csr")
        self.d = self.A.shape[1]
        self.rows = self.extend(self.risk)
        self.cache = set(np.where(np.array([total(n) for n in self.hi]) <= q + 1)[0])

    def extend(self, R):
        return sp.hstack(
            [sp.csr_matrix(R), sp.csr_matrix((len(R), self.d - self.m))], format="csr"
        )

    def fit(self, obj, eq=None, ub=None):
        # Separate omitted risk inequalities and verify the entire finite null.
        eqs = []
        rhs = []
        if self.E is not None:
            eqs.append(self.E)
            rhs.extend(np.zeros(self.m))
        if eq:
            eqs.append(self.extend([row for row, b in eq]))
            rhs.extend(b for row, b in eq)
        while True:
            pick = sorted(self.cache)
            rows = [self.A, self.rows[pick]]
            targets = [self.b, np.full(len(pick), 0.05 - 5e-9)]
            if ub:
                rows.append(self.extend([row for row, b in ub]))
                targets.append([b for row, b in ub])
            ans = linprog(
                np.r_[-obj, np.zeros(self.d - self.m)],
                A_ub=sp.vstack(rows),
                b_ub=np.concatenate(targets),
                A_eq=sp.vstack(eqs) if eqs else None,
                b_eq=rhs or None,
                bounds=(0, 1),
                method="highs",
                options={
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
            if ans.status == 2:
                return None
            assert ans.success, ans.message
            x = ans.x[: self.m]
            risk = self.risk @ x
            if risk.max() <= 0.05:
                assert (self.A @ ans.x - self.b).max(initial=0) < 1e-7
                if self.E is not None:
                    assert np.max(abs(self.E @ ans.x)) < 1e-7
                if eq:
                    assert all(abs(row @ x - b) < 1e-7 for row, b in eq)
                return ans.x
            add = set(np.flatnonzero(risk > 0.05)) - self.cache
            assert add
            self.cache.update(add)

    def matrices(self, n, amounts):
        unseen = 1 - np.asarray(self.states)[None, :, :] / np.maximum(n, 1)[:, None, :]
        extra = np.einsum("ijk,ik->ij", unseen, amounts[:, 1:])
        ks = [kernel(n, self.states, p) for p in self.ts]
        return np.hstack(ks), np.hstack(
            [
                k * (extra + amounts[:, 0, None] * (1 - float(p)))
                for k, p in zip(ks, self.ts)
            ]
        )

    def archive(self):
        src, fam, n, a = batches()
        self.H = n @ [1, 2]
        self.src = src
        self.fam = fam
        self.P, self.S = self.matrices(n, a)
        self.cast = src == "ToxCast"

    def metrics(self, mask):
        h = self.H
        return (
            self.P[mask & (h >= 10) & (h < 15)].mean(0),
            self.S[mask].mean(0),
            100 * self.P[mask & (h >= 15)].mean(0),
        )


if __name__ == "__main__":
    import time

    for g in [(10, 15), (10, 15, 17, 19), (10, 15, 17, 18, 19)]:
        for mode in ["composition", "scalar"]:
            start = time.time()
            t = Trial(g, mode)
            t.archive()
            p, s, r = t.metrics(t.cast)
            x = t.fit(p, [(s, 15), (r, 0.345)])
            print(g, mode, t.d, p @ x[: t.m], time.time() - start, flush=True)
