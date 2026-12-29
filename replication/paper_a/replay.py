"""Matched randomized panel replays and exact integration of the two-look designs."""

import json
from math import comb
from fractions import Fraction
from functools import lru_cache
import numpy as np
import pandas as pd
from panels import OUT, check
from boundaries import make, cs, GRID, DENSE, EXTRA
from frontier import reject

RULES = {
    k: tuple(tuple(a) for a in b)
    for k, b in json.loads((OUT / "frontier.json").read_text())["policies"].items()
}


@lru_cache(None)
def exact(s, d, name):
    # First crossings are disjoint. For a late crossing, remove early crossings
    # conditional on final counts via a 2/3 versus 1/3 split.
    r, t = RULES[name]

    def states(u):
        for j, p in enumerate(u):
            for i in range(min(s, p - j) + 1):
                if j <= d:
                    yield i, j, comb(s, i) * comb(d, j)

    first = sum(n for i, j, n in states(r))
    late = 0
    for i, j, n in states(t):
        late += n * sum(
            comb(i, a) * comb(j, b) * 2 ** (a + b)
            for a in range(i + 1)
            for b in range(j + 1)
            if not reject(r, a, b)
        )
    return Fraction(first, 2 ** (s + d)) + Fraction(late, 4 ** (s + d))


def layout(sizes, pos):
    S = int(sum(pos == 1))
    D = int(sum(pos >= 2))
    return dict(
        n=len(sizes),
        raw=int(pos.sum()),
        s=S,
        d=D,
        H=S + 2 * D,
        size=int(np.minimum(sizes, 2).sum()),
        **{k: float(exact(S, D, k)) for k in RULES},
    )


def simulate(ix, sizes, pos, reps=256):
    G = len(sizes)
    n = sum(sizes)
    ref = layout(sizes, pos)
    rng = np.random.default_rng(87111 + ix)
    order = rng.random((reps, G)).argsort(axis=1)
    grid = sorted(set(GRID + DENSE))
    probs = np.diff([0] + grid + [20]) / 20
    full = rng.multinomial(G, probs, size=reps).cumsum(axis=1)
    reg = full[:, [grid.index(t) for t in GRID]]
    dense = full[:, [grid.index(t) for t in DENSE]]
    fix = np.broadcast_to((G * np.array(GRID) + 19) // 20, reg.shape)

    def cumsum(v):
        return np.pad(np.cumsum(v[order], axis=1, dtype=np.int32), ((0, 0), (1, 0)))

    def read(mat, idx):
        return np.take_along_axis(mat, idx, axis=1)

    total = cumsum(sizes)
    single = cumsum(pos == 1)
    double = cumsum(pos >= 2)
    out = []

    def emit(method, idx, yes, no, k=20, q=15, c=2):
        assert not (yes & no).any()
        e = nidx = idx.shape[1]
        when = np.where((yes | no).any(axis=1), (yes | no).argmax(axis=1), e)
        labels = np.column_stack((read(total, idx), np.full(reps, n)))
        expense = labels[np.arange(reps), when]
        batch = np.diff(labels, axis=1, prepend=0)
        plates = (((batch + 79) // 80) * (np.arange(nidx + 1) <= when[:, None])).sum(
            axis=1
        )
        tested = np.column_stack((no, np.zeros(reps, bool)))[np.arange(reps), when]
        out.append(
            dict(
                method=method,
                k=k,
                q=q,
                cap=c,
                H=int(np.minimum(pos, c).sum()),
                size=int(np.minimum(sizes, c).sum()),
                reject=tested.mean(),
                saved=1 - expense.mean() / n,
                labels=expense.mean(),
                plates=plates.mean(),
                rounds=1 + when.mean(),
            )
        )

    cap = cumsum(np.minimum(sizes, 2))
    for label, idx in [("tags", reg), ("dense", dense), ("fixed", fix)]:
        s = read(single, idx)
        d = read(double, idx)
        h = s + 2 * d
        ok = (h >= 15) & (read(cap, idx) >= 20)
        if label == "tags":
            emit("accept", idx, ok, np.zeros_like(ok))
            for name, policy in RULES.items():
                no = np.zeros_like(ok)
                for t, limits in enumerate(policy, 2):
                    lim = np.array([*limits, -1])
                    no[:, t] = (s[:, t] + d[:, t]) <= lim[
                        np.minimum(d[:, t], len(limits))
                    ]
                emit(name, idx, ok, no)
                # Exploratory batching. With no early rejections before 50%, these
                # additional acceptance-only looks can be removed without changing risk.
                if name == "maximin":
                    emit("batched", idx[:, 2:], ok[:, 2:], no[:, 2:])
        elif label == "fixed":
            emit("hyper", idx, ok, h <= make(G=G)[0])
            tests = np.zeros((*h.shape, 2), bool)
            for col, m in enumerate(idx[0]):
                cells, inv = np.unique(256 * s[:, col] + d[:, col], return_inverse=True)
                tests[:, col] = np.asarray(
                    [cs(G, int(m), int(z) // 256, int(z) % 256) for z in cells]
                )[inv]
            emit("cs99", idx, ok, tests[:, :, 0])
            emit("cs1", idx, ok, tests[:, :, 1])
        else:
            emit(label, idx, ok, h <= make(15, 2, DENSE)[0])
    for k, q, c in EXTRA:
        h = read(cumsum(np.minimum(pos, c)), reg)
        emit(
            f"k{k}q{q}c{c}",
            reg,
            (h >= q) & (read(cumsum(np.minimum(sizes, c)), reg) >= k),
            h <= make(q, c)[0],
            k,
            q,
            c,
        )
    return ref, out


def main():
    check()
    truth = []
    results = []
    for i, p in enumerate(json.loads((OUT / "panels.json").read_text())):
        size, hit = np.array(p.pop("groups")).T
        if len(size) < 10:
            raise ValueError("insufficient groups")
        ref, data = simulate(i, size, hit)
        truth.append(dict(**p, **ref))
        results.extend(dict(**p, **r) for r in data)
        if i % 250 == 0:
            print(i, flush=True)
    pd.DataFrame(truth).to_csv(OUT / "exact_panels.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "replay.csv", index=False)


if __name__ == "__main__":
    main()
