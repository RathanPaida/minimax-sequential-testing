"""Post hoc matched replays on the archived fixed labels. No training."""

import json
import sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from optimal import OUT, probability

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boundaries import make  # noqa:E402
from replay import RULES  # noqa:E402

grids = {
    "half": (10,),
    "early": (6, 9, 12),
    "pair": (10, 15),
    "original": (2, 5, 10, 15),
    "equal5": (3, 6, 9, 12, 15),
    "late3": (10, 13, 15),
    "four80": (4, 8, 12, 16),
    "pair90": (12, 18),
    "dense90": (8, 10, 12, 14, 16, 18),
    "late95": (10, 15, 17, 19),
}


def tables():
    certs = json.loads((OUT / "certificates.json").read_text())
    out = {}
    for entry in certs:
        if (entry["q"], entry["cap"]) != (15, 2):
            continue
        key = ("mon" if entry["monotone"] else "any") + str(
            int(100 * F(entry["deadline"]))
        )
        mat = np.zeros((16, 16))
        for (s, d), val in zip(entry["observations"], entry["x"]):
            mat[s, d] = float(F(val))
        out[key] = mat
    return out


def summary(frame):
    result = []
    for (src, m), v in frame.groupby(["source", "method"]):
        result.append(
            dict(
                source=src,
                method=m,
                power=v[v.H < 15].reject.mean(),
                near=v[v.H.between(10, 14)].reject.mean(),
                false=v[v.H >= 15].reject.mean(),
                labels=v.labels.mean(),
                rounds=v.rounds.mean(),
                plates=v.plates.mean(),
            )
        )
    return pd.DataFrame(result)


def schedules(reps=256):
    trials = json.loads((OUT.parent / "panels.json").read_text())
    tab = tables()
    rows = []
    policies = []
    for key, g in grids.items():
        cuts, stats = make(grid=g)
        policies.append(
            dict(method=key, grid=str(g), cuts=str(cuts), risk=stats[-1]["risk"])
        )
    pd.DataFrame(policies).to_csv(OUT / "grids.csv", index=False)
    for z, item in enumerate(trials):
        size, good = np.asarray(item["groups"]).T
        rng = np.random.default_rng(54001 + z)
        tags = rng.integers(1, 21, size=(reps, len(size)))
        flat = (tags + 21 * np.arange(reps)[:, None]).ravel()

        def cum(vals):
            return (
                np.bincount(flat, weights=np.tile(vals, reps), minlength=21 * reps)
                .reshape(reps, 21)
                .astype(int)
                .cumsum(axis=1)
            )

        s = cum(good == 1)
        d = cum(good >= 2)
        h = s + 2 * d
        capacity = cum(np.minimum(size, 2))
        observed = cum(size)

        def save(key, g, rejection):
            # All methods use the same whole-group tags. A fractional rejection is
            # integrated at a single final checkpoint for randomized methods.
            positive = (h[:, g] >= 15) & (capacity[:, g] >= 20)
            cost = np.column_stack([observed[:, g], observed[:, 20]])
            plates = ((np.diff(cost, axis=1, prepend=0) + 79) // 80).cumsum(axis=1)
            if rejection.ndim == 1:
                when = np.where(positive.any(axis=1), positive.argmax(axis=1), len(g))
                assert not (rejection[when < len(g)] > 0).any()
                stop = rejection
            else:
                decide = positive | rejection
                when = np.where(decide.any(axis=1), decide.argmax(axis=1), len(g))
                stop = rejection.any(axis=1)
            idx = np.arange(reps)

            def average(x):
                val = x[idx, when]
                if rejection.ndim == 1:
                    val = val - (x[:, -1] - x[:, -2]) * stop
                return val.mean()

            rows.append(
                dict(
                    source=item["source"],
                    task=item["task"],
                    panel=item["panel"],
                    H=h[0, 20],
                    method=key,
                    reject=stop.mean(),
                    labels=average(cost),
                    rounds=1
                    + when.mean()
                    - (stop.mean() if rejection.ndim == 1 else 0),
                    plates=average(plates),
                )
            )

        for name, g in grids.items():
            save(name, g, h[:, g] <= make(grid=g)[0])
        for name in ["maximin", "composition"]:
            r = RULES[name]
            no = np.zeros((reps, 2), bool)
            for i, j in enumerate((10, 15)):
                v = np.array(r[i] + (-1,))
                no[:, i] = s[:, j] + d[:, j] <= v[d[:, j].clip(max=len(v) - 1)]
            save(name, (10, 15), no)
        for name, lookup in tab.items():
            t = int(name[3:]) // 5
            g = (10, t) if t > 10 else (t,)
            save(name, g, lookup[s[:, t].clip(max=15), d[:, t].clip(max=15)])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "schedule_panels.csv", index=False)
    m = summary(df)
    m.to_csv(OUT / "schedules.csv", index=False)
    print(m.query('source=="ToxCast"').round(5).to_string(index=False))
    print("matched schedules", reps * len(trials))


def integrated():
    from functools import lru_cache

    table = tables()

    @lru_cache(None)
    def get(n, key):
        a = table[key]
        t = F(int(key[3:]), 100)
        return sum(
            float(probability(n, (int(i), int(j)), t)) * a[i, j]
            for i, j in zip(*np.nonzero(a))
        )

    data = pd.read_csv(OUT.parent / "exact_panels.csv")
    rows = []
    for src, g in data.groupby("source"):
        for key in table:
            p = np.array([get((int(s), int(d)), key) for s, d in zip(g.s, g.d)])
            h = g.H.to_numpy()
            rows.append(
                dict(
                    source=src,
                    method=key,
                    power=p[h < 15].mean(),
                    near=p[(h >= 10) & (h < 15)].mean(),
                    false=p[h >= 15].mean(),
                    one_short=p[h == 14].mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "integrated.csv", index=False)


if __name__ == "__main__":
    integrated()
    schedules()
