"""Evaluate frozen conditional rejection probabilities. Integration uses no live outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
from math import comb

file = (
    Path(__file__).resolve().parents[2]
    / "runs/paper_a/sequential/matched_policies.json"
)
states = [(s, d) for d in range(8) for s in range(15 - 2 * d)]


def hazards(mode, first, second, budget=185):
    if len(first) != 2 or len(second) != 2:
        raise ValueError("two counts per checkpoint required")
    if any(type(v) is not int or v < 0 for v in (*first, *second)) or any(
        a > b for a, b in zip(first, second)
    ):
        raise ValueError("counts must be nonnegative and cumulative")
    if mode not in ("composition", "scalar") or budget not in (180, 185, 190):
        raise ValueError("unknown fit")
    x = json.loads(file.read_bytes())[mode][str(budget)]
    h = first[0] + 2 * first[1]
    k = second[0] + 2 * second[1]
    if h >= 15:
        return 0.0, 0.0
    a = x[states.index(first)] if mode == "composition" else x[h]
    if k >= 15:
        return a, 0.0
    if mode == "scalar":
        prior = a
        late = x[15 + k * (k + 1) // 2 + h]
    else:
        s, d = second
        prior = sum(
            x[states.index((i, j))]
            * comb(s, i)
            * comb(d, j)
            * 2 ** (i + j)
            / 3 ** (s + d)
            for i in range(s + 1)
            for j in range(d + 1)
        )
        late = x[len(states) + states.index(second)]
    assert 0 <= late <= 1 - prior + 1e-11
    return a, min(1, late / (1 - prior)) if prior < 1 else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=int, nargs=4, help="s1 d1 s2 d2")
    args = parser.parse_args()
    print("Policy file SHA256", hashlib.sha256(file.read_bytes()).hexdigest())
    for rule in ["scalar", "composition"]:
        early, late = hazards(rule, tuple(args.counts[:2]), tuple(args.counts[2:]))
        print(
            rule,
            "first conditional",
            early,
            "second conditional",
            late,
            "total",
            early + (1 - early) * late,
        )
