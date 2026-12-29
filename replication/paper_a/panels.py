"""Construct disjoint panels within assay, with label-blind grouping."""

from pathlib import Path
import hashlib
import json
import urllib.request
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs/paper_a"


def check():
    lock = json.loads((OUT / "lock.json").read_text())
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != lock["sha256"]:
        raise ValueError("plan hash")


def build():
    check()
    RDLogger.DisableLog("rdApp.*")
    keys = set()
    stats = []
    rows = []
    avail = []
    for j, (name, file, sha) in enumerate(
        [
            (
                "Tox21",
                "tox21.csv.gz",
                "45d09792492ce049039dd24aa27b07fc79ce20c573187d4d90bcd178c0c0d360",
            ),
            (
                "ToxCast",
                "toxcast_data.csv.gz",
                "02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6",
            ),
        ]
    ):
        path = OUT / file
        if not path.exists():
            urllib.request.urlretrieve(
                "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/" + file, path
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("unexpected release")
        d = pd.read_csv(path)
        cols = [x for x in d.columns if x not in ("mol_id", "smiles")]
        seen = set()
        ix = []
        groups = []
        bad = 0
        for i, sm in enumerate(d.smiles):
            mol = Chem.MolFromSmiles(sm) if isinstance(sm, str) else None
            if mol is None or not mol.GetNumAtoms():
                bad += 1
                continue
            key = Chem.MolToSmiles(mol, isomericSmiles=True)
            if key in seen:
                continue
            seen.add(key)
            ix.append(i)
            groups.append(
                MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                or "id" + str(i)
            )
        frame = d.iloc[ix]
        groups = np.asarray(groups)
        used = dup = 0
        sampled = set()
        for a, task in enumerate(cols):
            if j and task.upper().startswith("TOX21"):
                dup += 1
                continue
            values = frame[task].to_numpy(float)
            ok = np.flatnonzero(np.isfinite(values))
            assert np.isin(values[ok], [0, 1]).all()
            avail.append(dict(source=name, task=task, observed=len(ok)))
            if len(ok) < 1000:
                continue
            used += 1
            ids = np.random.default_rng(47801 + a + 10000 * j).permutation(ok)[:1000]
            sampled.update(ids.tolist())
            for index_late, ii in enumerate(ids.reshape(5, 200)):
                _, g = np.unique(groups[ii], return_inverse=True)
                size = np.bincount(g)
                pos = np.bincount(g, weights=values[ii]).astype(int)
                rows.append(
                    dict(
                        source=name,
                        task=task,
                        panel=index_late,
                        groups=list(zip(size.tolist(), pos.tolist())),
                    )
                )
        population = {
            Chem.MolToSmiles(Chem.MolFromSmiles(sm))
            for sm in frame.iloc[sorted(sampled)].smiles
        }
        stats.append(
            dict(
                source=name,
                nrows=len(d),
                bad=bad,
                unique=len(seen),
                tasks=len(cols),
                overlap_names=dup,
                included=used,
                sampled=len(population),
                sampled_overlap=len(keys & population),
            )
        )
        keys = population
        print(stats[-1], flush=True)
    pd.DataFrame(avail).to_csv(OUT / "available.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "sources.csv", index=False)
    (OUT / "panels.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    build()
