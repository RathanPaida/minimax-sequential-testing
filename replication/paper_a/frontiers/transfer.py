"""Frozen prefix transfers and a separately labelled ex post cost/risk standardization."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from grid import Trial, OUT
from scalar import Trees
from freeze import G


def evaluate(g, mode):
    t = Trees(g) if mode == "scalar" else Trial(g, mode)
    t.archive()
    cols = []
    base = set(t.cache)
    for key in sorted(set(t.fam[t.cast])):
        t.cache = set(base)
        if mode == "scalar":
            t.reset_pool()
        train = t.cast & (t.fam != key)
        ix = np.flatnonzero(t.cast & (t.fam == key))
        p, s, r = t.metrics(train)
        # Span both sides of the desired cost before pricing the matched solution.
        t.fit(s, [(r, 0.345)])
        t.fit(-s, [(r, 0.345)])
        v = t.fit(p, [(r, 0.345), (s, 10)])
        assert v is not None, key
        x = v[: t.m]
        a = np.zeros(t.m)
        a[: t.n] = 0.05
        cols.append(
            pd.DataFrame(
                dict(
                    idx=ix,
                    prefix=key,
                    H=t.H[ix],
                    power=t.P[ix] @ x,
                    saved=t.S[ix] @ x,
                    coin=t.P[ix] @ a,
                    coin_saved=t.S[ix] @ a,
                )
            )
        )
        print(mode, g, key, len(ix), flush=True)
    d = pd.concat(cols).sort_values("idx")
    assert d.idx.nunique() == len(d) == 1620
    return d


def stats(v):
    return np.array(
        [
            v.saved.mean(),
            v.loc[v.H >= 15, "power"].mean(),
            v.loc[v.H.between(10, 14), "power"].mean(),
        ]
    )


def run():
    summary = []
    panels = []
    for g in [(10, 15), G]:
        a = evaluate(g, "scalar")
        b = evaluate(g, "composition")
        assert a.idx.tolist() == b.idx.tolist()
        coin = a.assign(power=a.coin, saved=a.coin_saved)
        X, Y, C = map(stats, [a, b, coin])
        # Maximize the smaller retained weight. Only aggregate costs and feasible
        # risks enter the calibration, never near-quota detection.
        A = np.array([X, C, -Y, -C, [0, 0, 0]]).T[:2]
        ans = linprog(
            [0, 0, 0, 0, -1],
            A_eq=A,
            b_eq=[0, 0],
            A_ub=[[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [-1, 0, 0, 0, 1], [0, 0, -1, 0, 1]],
            b_ub=[1, 1, 0, 0],
            bounds=(0, 1),
        )
        assert ans.success
        i, j, k, coin_weight, _ = ans.x
        assert np.max(abs((i * X + j * C - k * Y - coin_weight * C)[:2])) < 1e-9
        for mode, df, r, u in [("scalar", a, i, j), ("composition", b, k, coin_weight)]:
            z = df.assign(
                power=r * df.power + u * df.coin, saved=r * df.saved + u * df.coin_saved
            )
            for label, frame in [("frozen", df), ("standardized", z)]:
                saved, harm, power = stats(frame)
                summary.append(
                    dict(
                        looks=len(g),
                        mode=mode,
                        analysis=label,
                        labels=200 - saved,
                        risk=harm,
                        power=power,
                        retained=r if label == "standardized" else 1,
                        coin=u if label == "standardized" else 0,
                    )
                )
                panels.append(frame.assign(looks=len(g), mode=mode, analysis=label))
        pd.DataFrame(summary).to_csv(OUT / "transfer.csv", index=False)
        pd.concat(panels).to_csv(OUT / "transfer_panels.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    run()
