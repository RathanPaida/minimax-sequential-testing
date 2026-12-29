"""Frozen, retrospective external endpoint analysis. Only aggregate inputs are distributed."""

import hashlib
import json
import sys
import urllib.request
import numpy as np
import pandas as pd
from grid import OUT, Trial

POLICY = "9ef5ff9d6f00f903234c7c3aa4ba22935863f5679de80bd96d29daeb0e6d25c4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon(f, known=None):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    seen = set()
    groups = []
    ix = []
    overlap = []
    for j, s in enumerate(f.smiles):
        a = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if a is None or not a.GetNumAtoms():
            continue
        k = Chem.MolToSmiles(a, isomericSmiles=True)
        if k in seen:
            continue
        seen.add(k)
        if known is not None:
            groups.append(
                MurckoScaffold.MurckoScaffoldSmiles(mol=a, includeChirality=False)
                or "id" + str(j)
            )
            ix.append(j)
            overlap.append(k in known)
    if known is None:
        return seen
    return f.iloc[ix].reset_index(drop=True), np.array(groups), np.array(overlap)


def preprocess():
    known = set()
    checks = {}
    manifest = OUT / "sources_external.csv"
    if manifest.exists():
        checks = dict(zip(pd.read_csv(manifest).source, pd.read_csv(manifest).sha256))

    def read(f):
        if not f.exists():
            urllib.request.urlretrieve(
                "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/" + f.name, f
            )
        return pd.read_csv(f)

    for name in ("tox21", "toxcast_data"):
        known.update(canon(read(OUT.parent / (name + ".csv.gz"))))
    summaries = []
    rows = []
    for key in ("muv", "clintox", "sider"):
        path = OUT / (key + ".csv.gz")
        data = read(path)
        if key in checks:
            assert checks[key] == digest(path)
        f, g, is_seen = canon(data, known)
        cols = (
            ["CT_TOX"]
            if key == "clintox"
            else [k for k in f.columns if k not in ("smiles", "mol_id", "id", "ID")]
        )
        summaries.append(
            dict(
                source=key,
                sha256=digest(path),
                original=len(data),
                unique=len(f),
                overlap=int(sum(is_seen)),
                tasks=len(cols),
            )
        )
        width = 5000 if key == "muv" else 200
        for col in cols:
            a = f[col].to_numpy(float)
            assert np.isin(a[np.isfinite(a)], [0, 1]).all()
            for group in ["excluded", "all"]:
                ok = np.flatnonzero(
                    np.isfinite(a) & ((~is_seen) if group == "excluded" else True)
                )
                ids = np.random.default_rng(421707).permutation(ok)
                for j, z in enumerate(
                    ids[: len(ids) // width * width].reshape(-1, width)
                ):
                    _, labels = np.unique(g[z], return_inverse=True)
                    size = np.bincount(labels)
                    pos = np.bincount(labels, weights=a[z]).astype(int)
                    typ = pos.clip(max=2)
                    counts = np.bincount(typ, minlength=3)
                    amounts = np.bincount(typ, weights=size, minlength=3).astype(int)
                    rows.append(
                        dict(
                            source=key,
                            endpoint=col,
                            subset=group,
                            panel=j,
                            available=len(ok),
                            width=width,
                            slots=np.minimum(size, 2).sum(),
                            raw=pos.sum(),
                            H=typ.sum(),
                            s=counts[1],
                            d=counts[2],
                            A0=amounts[0],
                            A1=amounts[1],
                            A2=amounts[2],
                        )
                    )
        print(summaries[-1], flush=True)
    pd.DataFrame(summaries).to_csv(manifest, index=False)
    pd.DataFrame(rows).to_csv(OUT / "external_input.csv", index=False)


def report():
    frozen = OUT / "policies.json"
    assert digest(frozen) == POLICY
    f = json.loads(frozen.read_bytes())
    t = Trial(f["grid"], "composition")
    assert list(map(tuple, f["states"])) == t.states
    df = pd.read_csv(OUT / "external_input.csv")
    P, S = t.matrices(df[["s", "d"]].to_numpy(), df[["A0", "A1", "A2"]].to_numpy())
    for k in ["scalar", "composition"]:
        x = np.array(f[k]).ravel()
        assert (t.risk @ x).max() <= 0.05 and (t.A @ x).max() < 1 + 1e-8
        df[k] = P @ x
        df[k + "_cost"] = df.width - S @ x
        df.loc[df.slots < 20, [k, k + "_cost"]] = np.nan
    df["delta"] = df.composition - df.scalar
    df.to_csv(OUT / "external_scores.csv", index=False)
    rows = []
    for (key, group), data in df.groupby(["source", "subset"]):
        v = data[data.slots >= 20]
        near = v[v.H.between(10, 14)]
        cap = v[(v.H < 15) & (v.raw >= 15)]
        a = dict(
            source=key,
            subset=group,
            n=len(v),
            excluded=len(data) - len(v),
            near=len(near),
            tasks=near.endpoint.nunique(),
            cap=len(cap),
            feasible=(v.H >= 15).sum(),
            delta=near.delta.mean(),
        )
        for m in ["scalar", "composition"]:
            a[m] = near[m].mean()
            a[m + "_excess"] = a[m] - 0.05
            a[m + "_all"] = v.loc[v.H < 15, m].mean()
            a[m + "_cap"] = cap[m].mean()
            a[m + "_risk"] = v.loc[v.H >= 15, m].mean()
            a[m + "_labels"] = v[m + "_cost"].mean()
            a[m + "_fraction"] = (v[m + "_cost"] / v.width).mean()
        if a["tasks"] >= 2:
            z = (
                v.assign(val=v.delta.where(v.H.between(10, 14)))
                .groupby("endpoint")
                .val.agg(["sum", "count"])
                .to_numpy()
            )
            draw = np.random.default_rng(340027).integers(len(z), size=(10000, len(z)))
            top, bot = z[draw].sum(axis=1).T
            a["lo"], a["hi"] = np.quantile(top[bot > 0] / bot[bot > 0], [0.025, 0.975])
            a["empty"] = int(sum(bot == 0))
        rows.append(a)
    pd.DataFrame(rows).to_csv(OUT / "external.csv", index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    if "--raw" in sys.argv:
        preprocess()
    report()
