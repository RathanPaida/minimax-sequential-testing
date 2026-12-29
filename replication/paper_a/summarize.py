"""Paired whole-assay resampling. All randomization probabilities for the two scheduled looks are exact."""

import numpy as np
import pandas as pd
from panels import OUT
from replay import RULES


def analyze():
    tables = []
    intervals = []
    mc = []
    validation = []
    data = pd.read_csv(OUT / "exact_panels.csv")
    for source, t in data.groupby("source", sort=False):
        x = t[t["size"] >= 20]
        masks = {
            "near": x.H.between(10, 14),
            "hard": x.H.between(6, 14),
            "infeasible": x.H < 15,
            "raw": x.raw < 15,
            "cap": (x.raw >= 15) & (x.H < 15),
            "feasible": x.H >= 15,
        }
        for name, mask in masks.items():
            f = x[mask]
            tables.append(
                dict(
                    source=source,
                    stratum=name,
                    panels=len(f),
                    tasks=f.task.nunique(),
                    **f[list(RULES)].mean().to_dict(),
                )
            )
            if not len(f):
                continue
            for cluster in ["task", "prefix"] if source == "ToxCast" else ["task"]:
                ids = t.task if cluster == "task" else t.task.str.split("_").str[0]
                indices = np.unique(ids)
                m = len(indices)
                grouped = f.groupby(ids)
                sizes = grouped.size().reindex(indices, fill_value=0)
                draws = np.random.default_rng(7342).multinomial(m, [1 / m] * m, 5000)
                samples = draws @ sizes.to_numpy()
                for a, b in [
                    ("composition", "original"),
                    ("composition", "later"),
                    ("maximin", "later"),
                    ("maximin", "composition"),
                ]:
                    sums = (
                        grouped[a]
                        .sum()
                        .sub(grouped[b].sum())
                        .reindex(indices, fill_value=0)
                    )
                    num = draws @ sums.to_numpy()
                    v = samples > 0
                    lo, hi = np.percentile(num[v] / samples[v], [2.5, 97.5])
                    intervals.append(
                        dict(
                            source=source,
                            stratum=name,
                            cluster=cluster,
                            clusters=(sizes > 0).sum(),
                            replicates=v.sum(),
                            a=a,
                            b=b,
                            delta=(f[a] - f[b]).mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    replay = pd.read_csv(OUT / "replay.csv")
    for (source, method), t in replay.groupby(["source", "method"], sort=False):
        z = t[t["size"] >= t.k]
        bad = z.H < z.q
        near = z.H.between(z.q - 5, z.q - 1)
        p = z.reject
        mc.append(
            dict(
                source=source,
                method=method,
                n=len(z),
                infeasible=bad.sum(),
                near=near.sum(),
                power=p[bad].mean(),
                near_power=p[near].mean(),
                false_stop=p[~bad].mean(),
                labels=z.labels.mean(),
                saved=z.saved.mean(),
                rounds=z.rounds.mean(),
                plates=z.plates.mean(),
            )
        )
        if method in RULES:
            j = z.merge(
                data, on=["source", "task", "panel", "H", "size"], validate="one_to_one"
            )
            assert len(z) == len(j)
            validation.append(
                dict(
                    source=source,
                    method=method,
                    n=len(j),
                    exact=j[method].mean(),
                    replay=j.reject.mean(),
                    delta=(j.reject - j[method]).mean(),
                )
            )
    for name, rows in [
        ("strata", tables),
        ("paired", intervals),
        ("operating", mc),
        ("validation", validation),
    ]:
        v = pd.DataFrame(rows)
        v.to_csv(OUT / (name + ".csv"), index=False)
        if name == "paired":
            v = v[(v.stratum == "near") & (v.a == "composition")]
        if name == "validation":
            continue
        print(v.round(5).to_string(index=False))


if __name__ == "__main__":
    analyze()
