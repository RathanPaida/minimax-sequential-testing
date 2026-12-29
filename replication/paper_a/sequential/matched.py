"""Retrospective equal-cost envelope. Exact integration of label counts, numerical optimization."""

from functools import lru_cache
import json
from fractions import Fraction as F
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from delay import Game, OUT, ROOT, times, states, probability

sys.path.insert(0, str(ROOT / "paper_a"))
from replay import exact  # noqa: E402


@lru_cache(None)
def kernel(n):
    return np.array([[float(probability(n, x, p)) for x in states] for p in times])


def matrices(game):
    project = np.array(
        [[game.dense(game.project(j, t)) for j in range(len(states))] for t in range(2)]
    )
    xs = np.array(states)
    sources = []
    H = []
    probability_rows = []
    saved_rows = []
    for f in json.loads((OUT.parent / "panels.json").read_text()):
        size, obs = np.array(f["groups"]).T
        assert size.sum() == 200
        typ = obs.clip(max=2)
        n = tuple(map(int, np.bincount(typ, minlength=3)[1:]))
        H.append(n[0] + 2 * n[1])
        sources.append(f["source"])
        amounts = np.bincount(typ, weights=size, minlength=3)
        unseen = (1 - xs / np.maximum(n, 1)) @ amounts[1:]
        conditional = np.array([unseen + amounts[0] * (1 - float(p)) for p in times])
        K = kernel(n)
        probability_rows.append(np.einsum("ij,ijk->k", K, project))
        saved_rows.append(np.einsum("ij,ijk->k", K * conditional, project))
    return (
        np.array(sources),
        np.array(H),
        np.array(probability_rows),
        np.array(saved_rows),
    )


def matched(game):
    src, H, P, S = matrices(game)
    cast = src == "ToxCast"
    groups = np.array(
        [
            f["task"].split("_")[0]
            for f in json.loads((OUT.parent / "panels.json").read_text())
        ]
    )
    records = []
    for held in sorted(set(groups[cast])) + ["ceiling"]:
        train = cast & (groups != held)
        test = cast & ((groups == held) if held != "ceiling" else True)
        b = P[train & (H >= 15)].mean(0)
        c = S[train].mean(0)
        a = P[train & (H >= 10) & (H < 15)].mean(0)
        A = [c, b * 100]
        rhs = [10, 0.345]
        args = dict(A_eq=A, b_eq=rhs, A_ub=game.U, b_ub=game.b - 1e-9)
        if held == "ceiling":
            args = dict(
                A_ub=np.vstack([game.U, -c, b * 100]),
                b_ub=np.r_[game.b - 1e-9, -15, 0.345],
            )
        fit = linprog(
            -a,
            **args,
            bounds=(0, 1),
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        assert fit.success, (held, fit.message)
        x = fit.x.clip(0, 1)
        assert (game.U @ x <= game.b).all()
        for i in np.flatnonzero(test):
            records.append(
                dict(
                    mode=game.mode,
                    held=held,
                    index=i,
                    H=H[i],
                    reject=P[i] @ x,
                    cost=200 - S[i] @ x,
                )
            )
    pd.DataFrame(records).to_csv(OUT / ("holdout_" + game.mode + ".csv"), index=False)
    target = P[cast & (H >= 10) & (H < 15)].mean(0)
    harm = P[cast & (H >= 15)].mean(0)
    cost = S[cast].mean(0)
    entries = []
    policies = {}
    for budget in (190, 185, 180):
        # Common 0.345% average harm and 5% worst harm, exact in the model to solver tolerance.
        ans = linprog(
            -target,
            A_ub=game.U,
            b_ub=game.b - 1e-9,
            A_eq=[cost, harm * 100],
            b_eq=[200 - budget, 0.345],
            bounds=(0, 1),
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        assert ans.success, ans.message
        x = ans.x.clip(0, 1)
        policies[budget] = x
        assert (
            np.max(game.U @ x - game.b) < 0
            and abs(harm @ x - 0.00345) < 1e-9
            and abs(cost @ x - 200 + budget) < 1e-7
        )
        for source in ("ToxCast", "Tox21"):
            subset = src == source
            near = subset & (H >= 10) & (H < 15)
            entries.append(
                dict(
                    mode=game.mode,
                    budget=budget,
                    source=source,
                    near=(P[near] @ x).mean(),
                    gain=(P[near] @ x).mean() - 0.05,
                    false=(P[subset & (H >= 15)] @ x).mean(),
                    cost=200 - (S[subset] @ x).mean(),
                    worst=(game.U @ x)[: len(game.risk)].max(),
                )
            )
    return entries, policies


def run():
    allrows = []
    stored = {}
    data = pd.read_csv(OUT / "kinase.csv")
    assert (data.H == data.s + 2 * data.d).all()
    data["cap"] = (data.slots >= 20) & (data.raw >= 15) & (data.H < 15)
    data["short"] = (data.slots >= 20) & (data.raw < 15)
    data["feasible"] = (data.slots >= 20) & (data.H >= 15)
    data["size"] = data.slots < 20
    assert data[["cap", "feasible", "size", "short"]].sum(axis=1).eq(1).all()
    for mode in ("composition", "scalar"):
        g = Game(mode)
        rows, policies = matched(g)
        allrows += rows
        stored[mode] = {str(k): x.tolist() for k, x in policies.items()}

        @lru_cache(None)
        def detect(s, d):
            return g.dense(g.law((s, d))) @ policies[185]

        data[mode] = [detect(s, d) for s, d in zip(data.s, data.d)]
    df = pd.DataFrame(allrows)
    df.to_csv(OUT / "matched.csv", index=False)
    (OUT / "matched_policies.json").write_text(json.dumps(stored, indent=1))
    for rule in ("original", "maximin"):
        data[rule] = [float(exact(s, d, rule)) for s, d in zip(data.s, data.d)]
    cols = ["original", "maximin", "scalar", "composition"]
    rows = []
    for (style, level), v in data.groupby(["style", "level"]):
        z = v[v.cap]
        a = dict(
            style=style,
            level=level,
            n=len(v),
            size=v["size"].sum(),
            raw=v.short.sum(),
            limited=len(z),
            targets=z.uid.nunique(),
            feasible=v.feasible.sum(),
        )
        for name in cols:
            a[name] = z[name].mean()
            a[name + "_gain"] = z[name].mean() - float(F(1, 20))
            a[name + "_false"] = v.loc[v.feasible, name].mean()
            a[name + "_target"] = z.groupby("uid")[name].mean().mean()
        rows.append(a)
    data.to_csv(OUT / "kinase_scores.csv", index=False)
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "cap.csv", index=False)
    print(df.round(6).to_string(index=False))
    print(report.iloc[:, :8].join(report[cols]).round(5).to_string(index=False))


if __name__ == "__main__":
    run()
