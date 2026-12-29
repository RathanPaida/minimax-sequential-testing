"""Exploratory named-kinase analyses of measured outcomes, with overlapping permutations."""

from replay import layout
from panels import OUT, HERE
import pandas as pd
import numpy as np
import hashlib


def main():
    path = HERE.parent / "runs/full_updated/processed/kinome_long_v3.parquet"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "76ab324c18254853a8302829ea2b5fc0b1f58024ca02b92e590a452bb22caa52"
    )
    targets = {"Q07912": "TNK2", "P12931": "SRC", "P00519": "ABL1", "P06239": "LCK"}
    data = pd.read_parquet(
        path,
        columns=[
            "standard_type",
            "censored",
            "pact",
            "scaffold",
            "uniprot_id",
            "inchikey_block1",
        ],
    )
    d = data[
        (data.standard_type == "IC50")
        & (data.censored == 0)
        & data.uniprot_id.isin(targets)
    ].dropna()
    d = (
        d[d.scaffold.str.len() > 0]
        .groupby(["uniprot_id", "inchikey_block1"], as_index=False)
        .agg(
            scaffold=("scaffold", "first"),
            pact=("pact", "median"),
            variants=("scaffold", "nunique"),
        )
    )
    rows = []
    for uid, name in targets.items():
        t = d[(d.variants == 1) & (d.uniprot_id == uid)]
        print(name, len(t))
        if len(t) < 200:
            continue
        for i in range(5):
            panel = t.iloc[np.random.default_rng(47801 + i).permutation(len(t))[:200]]
            g = pd.factorize(panel.scaffold)[0]
            for level in (7, 8, 9):
                size = np.bincount(g)
                pos = np.bincount(g, weights=panel.pact >= level).astype(int)
                rows.append(
                    dict(
                        task=name,
                        uid=uid,
                        available=len(t),
                        panel=i,
                        level=level,
                        **layout(size, pos),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "neighbors.csv", index=False)
    print(df.query("level==8")[["task", "raw", "H", "composition", "maximin"]])


if __name__ == "__main__":
    main()
