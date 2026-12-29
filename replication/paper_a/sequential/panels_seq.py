"""Blind allocation by scaffold with a random partition of the same eligible keys."""

from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/paper_a/sequential"
OUT.mkdir(exist_ok=True, parents=True)


def build():
    path = ROOT / "runs/full_updated/processed/kinome_long_v3.parquet"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "76ab324c18254853a8302829ea2b5fc0b1f58024ca02b92e590a452bb22caa52"
    )
    a = pd.read_parquet(
        path,
        columns=[
            "standard_type",
            "censored",
            "pact",
            "scaffold",
            "uniprot_id",
            "inchikey_block1",
        ],
    ).dropna()
    a = a[(a.standard_type == "IC50") & (a.censored == 0) & (a.scaffold.str.len() > 0)]
    a = a.groupby(["uniprot_id", "inchikey_block1"], as_index=False).agg(
        scaffold=("scaffold", "first"),
        score=("pact", "median"),
        variants=("scaffold", "nunique"),
    )
    a = a[a.variants == 1]
    rows = []
    for uid, part in a.groupby("uniprot_id"):
        if len(part) < 1000 and uid not in ["Q07912", "P12931", "P00519", "P06239"]:
            continue
        rng = np.random.default_rng(231756)
        part = part.iloc[rng.permutation(len(part))[: min(len(part) // 200, 10) * 200]]
        groups = pd.factorize(part.scaffold)[0]
        rank = rng.permutation(groups.max() + 1)
        for style, order in [
            ("shuffled", np.arange(len(groups))),
            ("blocked", np.argsort(rank[groups], kind="stable")),
        ]:
            for j, indices in enumerate(order.reshape(-1, 200)):
                g = pd.factorize(groups[indices])[0]
                size = np.bincount(g)
                scores = part.score.to_numpy()[indices]
                for level in [7, 8, 9]:
                    pos = np.bincount(g, weights=scores >= level).astype(int)
                    rows.append(
                        dict(
                            uid=uid,
                            style=style,
                            panel=j,
                            level=level,
                            slots=np.minimum(size, 2).sum(),
                            raw=pos.sum(),
                            s=(pos == 1).sum(),
                            d=(pos >= 2).sum(),
                            H=np.minimum(pos, 2).sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kinase.csv", index=False)
    print(df.uid.nunique(), df.groupby(["style", "level"]).size())


if __name__ == "__main__":
    build()
