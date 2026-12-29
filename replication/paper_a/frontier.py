"""Exhaustive monotone two-look policies. Tuples index doubles and store max non-empty groups."""

from itertools import product
from math import comb
from functools import lru_cache
from fractions import Fraction
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from panels import check, OUT


def policy(a, b, extra=False):
    def scalar(x):
        return [x - j for j in range(x // 2 + 1)]

    first, last = scalar(a), scalar(b)
    if extra:
        first[0] = 3
        last[:2] = [6, 5]
    return (tuple(first), tuple(last))


named = {
    "original": policy(2, 5),
    "later": policy(1, 6),
    "composition": policy(2, 5, True),
    "single": policy(-1, 6),
}


def reject(reg, s, d):
    return d < len(reg) and s + d <= reg[d]


def atoms(n):
    return [
        (i, j, comb(n, j) * comb(j, i) * 2**i)
        for j in range(n + 1)
        for i in range(j + 1)
    ]


@lru_cache(None)
def paths(s, d):
    return [(a, b, u, v, x * y) for (a, u, x), (b, v, y) in product(atoms(s), atoms(d))]


@lru_cache(None)
def rates(s, d, r):
    first = last = 0
    for a, b, u, v, count in paths(s, d):
        if reject(r[0], a, b):
            first += count
        elif reject(r[1], u, v):
            last += count
    return first, (first + last), 4 ** (s + d)


def compositions(h):
    return [(h - 2 * j, j) for j in range(h // 2 + 1)]


def valid(rule):
    for s, d in reversed(compositions(15)):
        _, n, den = rates(s, d, rule)
        if 20 * n > den:
            return False
    return True


def regions(first):
    def step(prev, top):
        yield prev
        for p in range(len(prev), top + 1):
            new = prev + (p,)
            if not valid((new, ()) if first else ((), new)):
                break
            yield from step(new, p)

    return list(step((), 14))


def includes(outer, inner):
    return len(outer) >= len(inner) and all(a >= b for a, b in zip(outer, inner))


def dominates(a, b):
    return all(includes(x, y) for x, y in zip(a, b))


def objectives(r):
    powers = []
    savings = []
    for h in range(10, 15):
        vals = [rates(s, d, r) for s, d in compositions(h)]
        powers.append(sum(Fraction(n, z) for _, n, z in vals) / len(vals))
        savings.append(sum(Fraction(n + a, 4 * z) for a, n, z in vals) / len(vals))
    return min(Fraction(n, z) for _, n, z in vals), sum(powers) / 5, sum(savings) / 5


def certificate(valid_rules):
    matrix = np.array(
        [
            [b / z for a, b, z in (rates(s, d, r) for s, d in compositions(14))]
            for r in valid_rules
        ]
    )
    # Adversary chooses composition weights, player randomizes over valid deterministic rules.
    result = linprog(
        [0.0] * 8 + [1],
        A_ub=np.column_stack([matrix, -np.ones(len(matrix))]),
        b_ub=np.zeros(len(matrix)),
        A_eq=[[1.0] * 8 + [0]],
        b_eq=[1],
    )
    assert result.success
    player = -result.ineqlin.marginals
    lower = min(player @ matrix)
    upper = max(matrix @ result.x[:8])
    assert abs(lower - upper) < 1e-9 and abs(sum(player) - 1) < 1e-9
    return dict(
        player=[(int(i), float(player[i])) for i in np.flatnonzero(player > 1e-10)],
        adversary=result.x[:8].tolist(),
        lower=lower,
        upper=upper,
    )


def run():
    check()
    first = regions(True)
    last = regions(False)
    good = [r for r in product(first, last) if valid(r)]
    print("regions", len(first), len(last), "valid", len(good), flush=True)
    front = [r for r in good if not any(a != r and dominates(a, r) for a in good)]
    assert all(r in good for r in named.values())
    opt = max(good, key=objectives)
    rules = {**named, "maximin": opt}
    c = certificate(front)
    meta = dict(
        first=len(first),
        late=len(last),
        valid=len(good),
        maximal=len(front),
        mixed=c,
        policies=rules,
        front=front,
    )
    (OUT / "frontier.json").write_text(json.dumps(meta, indent=2))
    rows = []
    audit = []
    for r in good:
        m, u, w = objectives(r)
        risk = max(
            Fraction(n, z) for a, n, z in [rates(s, d, r) for s, d in compositions(15)]
        )
        rows.append(
            dict(
                first=str(r[0]),
                late=str(r[1]),
                labels=" ".join(k for k, v in rules.items() if r == v),
                maximal=r in front,
                risk=float(risk),
                minimum=float(m),
                average=float(u),
                uninspected=float(w),
            )
        )
    for k, r in rules.items():
        for h in range(16):
            for s, d in compositions(h):
                a, n, z = rates(s, d, r)
                audit.append(
                    dict(
                        rule=k,
                        H=h,
                        s=s,
                        d=d,
                        first=str(Fraction(a, z)),
                        exact=str(Fraction(n, z)),
                        probability=n / z,
                    )
                )
    df = pd.DataFrame(rows)
    df["efficient"] = [
        not (
            ((df.average >= row.average) & (df.uninspected >= row.uninspected))
            & ((df.average > row.average) | (df.uninspected > row.uninspected))
        ).any()
        for row in df.itertuples()
    ]
    df.to_csv(OUT / "frontier.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "exact.csv", index=False)
    print(df[df.maximal | (df.labels != "")].to_string(index=False))
    print(c)


if __name__ == "__main__":
    run()
