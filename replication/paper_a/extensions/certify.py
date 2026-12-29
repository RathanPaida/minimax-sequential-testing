"""Independent rational checks without optimizer. Validate all nulls, all alternatives, and dual prices."""

from fractions import Fraction as F
from itertools import product
from math import comb, prod, ceil
from pathlib import Path
import json
from collections import Counter
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "runs/paper_a/extensions"


def verify(cert, null_law=None):
    q, c, p, mono = cert["q"], cert["cap"], F(cert["deadline"]), cert["monotone"]
    obs = [tuple(x) for x in cert["observations"]]
    assert len(set(obs)) == len(obs)
    x = [F(v) for v in cert["x"]]
    v = x.pop()
    assert all(0 <= z <= 1 for z in x) and v == F(cert["value"])

    def h(a):
        return sum(i * n for i, n in enumerate(a, 1))

    alt = [
        a[::-1]
        for a in product(*(range(ceil(q / i)) for i in range(c, 0, -1)))
        if h(a[::-1]) < q
    ]
    assert obs == alt

    def coefficients(n):
        z = sum(n)
        s = p.numerator
        t = p.denominator
        return [
            F(
                prod(comb(i, j) for i, j in zip(n, a))
                * s ** sum(a)
                * (t - s) ** (z - sum(a)),
                t**z,
            )
            if sum(a) <= z
            else F(0)
            for a in obs
        ]

    def prob(z):
        return sum(u * w for u, w in zip(z, x))

    ee = [prob(coefficients(n)) for n in alt]
    assert min(ee) == v
    bounds = [max(ceil(F(q, i)), ceil(F((q - 1) // i, 1) / p)) for i in range(1, c + 1)]
    hi = []
    maximum = F(0)
    for n in product(*(range(b + 1) for b in bounds)):
        if h(n) < q:
            continue
        if mono and h(n) != q:
            continue
        mass = coefficients(n) if null_law is None else null_law(n, obs)
        hi.append(mass)
        maximum = max(maximum, prob(mass))
    assert maximum == F(cert["worst"]) <= F(1, 20)
    target = [n for n in alt if not mono or h(n) == q - 1]
    order = []
    if mono:
        for j, a in enumerate(obs):
            if h(a) == q - 1:
                continue
            for i in range(c):
                b = list(a)
                if i:
                    b[i - 1] -= 1
                if min(b) < 0:
                    continue
                b[i] += 1
                k = obs.index(tuple(b))
                assert x[j] >= x[k]
                order.append((j, k))
    assert len(hi) + len(target) + len(order) == cert["rows"]
    values = Counter()
    power = F()
    cost = F()
    for key, value in cert["y"].items():
        price = F(value)
        i = int(key)
        assert price > 0 and 0 <= i < cert["rows"]
        if i < len(hi):
            cost += price / 20
            values.update({j: -price * w for j, w in enumerate(hi[i])})
        elif i < len(hi) + len(target):
            power += price
            values.update(
                {j: price * w for j, w in enumerate(coefficients(target[i - len(hi)]))}
            )
        else:
            j, k = order[i - len(hi) - len(target)]
            values[j] += price
            values[k] -= price
    assert power == 1 and cost + sum(max(0, z) for z in values.values()) == v
    return len(hi), len(alt)


if __name__ == "__main__":
    certs = json.loads((OUT / "certificates.json").read_text())
    assert len(certs) == 30
    rows = []
    for cert in certs:
        a, b = verify(cert)
        rows.append(
            dict(
                q=cert["q"],
                cap=cert["cap"],
                deadline=cert["deadline"],
                monotone=cert["monotone"],
                nulls=a,
                alternatives=b,
                exact_primal=cert["value"],
                exact_dual=cert["value"],
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "verified.csv", index=False)
    print("Exact primal and dual certificates:", len(rows))
