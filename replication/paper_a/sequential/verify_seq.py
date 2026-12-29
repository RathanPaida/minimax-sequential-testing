"""Validate paths against explicit tag enumeration and regenerate exhibits."""

from fractions import Fraction as F
from itertools import product
import json
import numpy as np
import pandas as pd
from delay import OUT, Game, states, times, probability


def check_paths(game):
    # Count every possible assignment of four quarters to five groups.
    size = np.array([3, 2, 4, 1, 2])
    contribution = np.array([0, 1, 1, 2, 2])
    pop = (2, 2)
    exact = np.zeros(game.dim)
    money = np.zeros(game.dim)
    for tags in product(range(4), repeat=5):
        z = []
        for t in range(2):
            due = np.array(tags) < (2 + t)
            x = tuple(int((due & (contribution == i)).sum()) for i in [1, 2])
            h = x[0] + 2 * x[1]
            z.append(h)
            if game.mode == "scalar":
                j = h if not t else game.m + game.late.index(tuple(z))
            else:
                j = t * game.m + states.index(x)
            exact[j] += 1
            money[j] += size[~due].sum()
    assert np.allclose(exact / 1024, game.dense(game.law(pop)), atol=1e-13, rtol=0)
    analytical = np.zeros(game.dim)
    for t, p in enumerate(times):
        for j, (s, d) in enumerate(states):
            rem = 3 * (1 - p) + 6 * (1 - F(s, 2)) + 3 * (1 - F(d, 2))
            analytical += game.dense(game.project(j, t)) * float(
                probability(pop, (s, d), p) * rem
            )
    assert np.allclose(money / 1024, analytical, atol=1e-13, rtol=0)
    if game.mode == "composition":
        # For a fully observed scalar path the late stop coin must be conditional on survival.
        policy = json.loads((OUT / "matched_policies.json").read_text())[game.mode][
            "185"
        ]
        for j, r in enumerate(game.path):
            surv = 1 - sum(float(a) * policy[k] for k, a in r.items() if k < game.m)
            assert 0 <= policy[game.m + j] <= surv + 1e-12


def validate():
    certs = json.loads((OUT / "delay_certificates.json").read_text())
    assert len(certs) == 24
    for mode in ["composition", "scalar", "advance"]:
        g = Game(mode)
        for c in certs:
            if c["mode"] == mode:
                assert g.verify(c)["gap"] < 1e-7
        check_paths(g)
    df = pd.read_csv(OUT / "delay.csv")
    d = df.pivot(index="weight", columns="mode", values="value")
    assert (d.composition >= d.advance - 1e-8).all() and (
        d.composition >= d.scalar - 1e-8
    ).all()
    assert (d.composition.diff().dropna() >= -1e-8).all()
    assert d.loc[0.8, "composition"] > d.loc[0.8, "advance"] + 0.001
    assert abs(d.loc[1, "composition"] - float(F(325750969, 4034232320))) < 1e-9
    assert abs(d.loc[0, "composition"] - 0.0665521327) < 1e-9
    out = []
    for m in ["scalar", "composition"]:
        a = pd.read_csv(OUT / ("holdout_" + m + ".csv"))
        for h, v in list(a.groupby("held")) + [("pooled", a[a.held != "ceiling"])]:
            if h in ("pooled", "ceiling"):
                assert len(v) == v["index"].nunique() == 1620
            near = v[v.H.between(10, 14)]
            out.append(
                dict(
                    mode=m,
                    held=h,
                    n=len(v),
                    near_count=len(near),
                    cost=v.cost.mean(),
                    near=near.reject.mean(),
                    gain=near.reject.mean() - 0.05,
                    false=v[v.H >= 15].reject.mean(),
                )
            )
    s = pd.DataFrame(out)
    s.to_csv(OUT / "checks.csv", index=False)
    raw = pd.read_csv(OUT / "kinase.csv")
    assert raw.uid.nunique() == 89 and len(raw) == 4596
    a = raw.groupby(["uid", "level", "style"]).raw.sum().unstack()
    assert (a.shuffled == a.blocked).all()
    # Retain raw power and excess over the coin for older comparisons as separate fields.
    results = []
    for name, keys in {
        "strata": ["source", "stratum", "method"],
        "extensions/integrated": ["source", "method"],
        "extensions/schedules": ["source", "method"],
        "extensions/optima": ["q", "cap", "deadline", "monotone"],
        "extensions/error_bounds": ["kind", "error"],
        "extensions/errors": ["source", "kind", "loss", "fp", "subset"],
        "operating": ["source", "method"],
    }.items():
        tab = pd.read_csv(OUT.parent / (name + ".csv"))
        for _, r in tab.iterrows():
            metrics = ["power", "near_power", "one_short", "robust_value"]
            if name == "strata" and r.stratum != "feasible":
                metrics = ["original", "later", "composition", "single", "maximin"]
            elif name == "extensions/errors" and r["subset"] in ("near", "infeasible"):
                metrics = ["M", "R", "guarded_R", "missing_upper"]
            elif name != "operating":
                metrics += ["near"]
            for col in metrics:
                if col in tab and pd.notna(r[col]):
                    assert 0 <= r[col] <= 1
                    results.append(
                        dict(
                            table=name,
                            key="/".join(str(r[k]) for k in keys if k in r),
                            metric=col,
                            power=r[col],
                            gain=r[col] - 0.05,
                        )
                    )
    pd.DataFrame(results).to_csv(OUT / "coin.csv", index=False)
    print(
        "24 rational brackets, 3 path enumerations, transfer and panel invariants passed."
    )


if __name__ == "__main__":
    validate()
