"""Freeze one local panel once. Check a complete batch of masked group totals."""

import argparse
import csv
import json
from random import SystemRandom
from collections import Counter


def freeze(frame, plan, rule):
    if rule not in ("C", "M", "M-batched"):
        raise ValueError("choose a prespecified rule")
    with open(frame, encoding="utf-8-sig", newline="") as f:
        ids = [r["group"].strip() for r in csv.DictReader(f)]
    if not ids or not all(ids):
        raise ValueError("need one nonempty group per member")
    rng = SystemRandom()
    with open(plan, "x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "size", "tag", "rule"])
        for key, n in Counter(ids).items():
            w.writerow([key, n, rng.randint(1, 20), rule])


def read(path):
    result = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            g = row["group"].strip()
            if not g or g in result:
                raise ValueError("unknown or duplicate group")
            result[g] = row
    return result


def decision(plan, labels, look):

    p = read(plan)
    chosen = {r["rule"] for r in p.values()}
    if len(chosen) != 1 or not chosen <= {"C", "M", "M-batched"}:
        raise ValueError("invalid policy")
    rule = chosen.pop()
    cuts = {10: (3, 1), 15: (6, 5, 3) if rule == "C" else (7, 5, 4), 20: ()}
    if rule != "M-batched":
        cuts = {2: (), 5: (), **cuts}
    if look not in cuts:
        raise ValueError("unplanned look")
    y = read(labels)
    if not p or any(
        not 1 <= int(r["tag"]) <= 20 or int(r["size"]) < 1 for r in p.values()
    ):
        raise ValueError("invalid frozen plan")
    if {g for g, r in p.items() if int(r["tag"]) <= look} != set(y):
        raise ValueError("expected exactly the cumulative inspected groups")
    for g, r in y.items():
        if not 0 <= int(r["hits"]) <= int(r["measured"]) == int(p[g]["size"]):
            raise ValueError("incomplete group or impossible hit count")
    for t, cut in cuts.items():
        subset = [r for g, r in y.items() if int(p[g]["tag"]) <= t]
        h = sum(min(int(r["hits"]), 2) for r in subset)
        n = sum(min(int(r["measured"]), 2) for r in subset)
        d = sum(int(r["hits"]) >= 2 for r in subset)
        action = (
            "feasible"
            if n >= 20 and h >= 15
            else "early_rejection"
            if d < len(cut) and h - d <= cut[d]
            else "size_shortage"
            if t == 20 and n < 20
            else "hit_shortage"
            if t == 20
            else "continue"
        )
        if action != "continue" or t == look:
            return dict(
                rule=rule,
                singles=h - 2 * d,
                doubles=d,
                look=t,
                action=action,
                capped_hits=h,
                capacity=n,
                labels=sum(int(r["measured"]) for r in subset),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--freeze", metavar="FRAME")
    task.add_argument("--labels")
    parser.add_argument("--look", type=int)
    parser.add_argument("--rule", choices=["C", "M", "M-batched"])
    args = parser.parse_args()
    if args.labels and args.rule:
        parser.error("policy is frozen in the plan")
    if args.freeze:
        freeze(args.freeze, args.plan, args.rule)
    else:
        print(json.dumps(decision(args.plan, args.labels, args.look)))
