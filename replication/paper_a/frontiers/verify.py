"""Audit the published decision array, solver reductions, and reported comparisons."""

import base64
import json
import zlib
import numpy as np
import pandas as pd
from grid import OUT, Trial
from scalar import Trees
from freeze import G
from external import POLICY, digest
from envelope import menu
from structure import interval


def verify():
    path = OUT / "policies.json"
    assert digest(path) == POLICY
    f = json.loads(path.read_bytes())
    t = Trees(G)
    cum = np.zeros(t.PT.shape[1])
    assert sum(w for w, b in f["trees"]) <= 1 + 1e-9
    for w, b in f["trees"]:
        u = np.unpackbits(
            np.frombuffer(zlib.decompress(base64.b64decode(b)), dtype=np.uint8)
        )
        assert len(u) >= len(cum) and w > 0
        cum += w * u[: len(cum)]
    assert max(t.A @ np.r_[np.zeros(t.m), cum]) <= 1e-10
    assert np.max(abs(t.PT @ cum - np.array(f["scalar"]).ravel())) < 1e-10
    t.archive()
    p, s, r = t.metrics(t.cast)
    for mode in ["composition", "scalar"]:
        x = np.array(f[mode]).ravel()
        assert abs(s @ x - 15) < 1e-6 and abs(r @ x - 0.345) < 1e-6
        assert np.max(t.risk @ x) <= 0.05
        assert abs(p @ x - (0.72722534 if mode == "composition" else 0.70504315)) < 1e-6
    for g in [(10, 15), (10, 15, 17, 19), (10, 15, 17, 18, 19)]:
        model = Trial(g, "scalar")
        model.archive()
        p, s, r = model.metrics(model.cast)
        value = p @ model.fit(p, [(s, 15), (r, 0.345)])[: model.m]
        file = next(k for k, v in menu.items() if v == g)
        d = pd.read_csv(OUT / "curves" / (file + ".csv"))
        check = d[(d["mode"] == "scalar") & (abs(d.labels - 185) < 1e-6)].power.max()
        assert abs(value - check) < 1e-6
    ds = pd.read_csv(OUT / "extended_delay.csv")
    assert len(ds) == 180 and ds.gap.max() < 1e-6
    for e in ds.query("weight==1").itertuples():
        lo, hi = interval(e.q, e.cap, int(e.grid.split("-")[-1]) / 20)
        assert lo <= e.upper + 1e-9 and e.value <= hi + 1e-9
    assert len(json.loads((OUT / "extended_bounds.json").read_text())) == len(ds)
    df = pd.read_csv(OUT / "transfer.csv")
    for n in (2, 6):
        v = df[(df.looks == n) & (df.analysis == "standardized")]
        assert (
            len(v) == 2
            and v.risk.max() - v.risk.min() < 1e-10
            and v.labels.max() - v.labels.min() < 1e-9
        )
    z = pd.read_csv(OUT / "external.csv")
    v = z[(z.source == "muv") & (z.subset == "excluded")].iloc[0]
    assert (v.n, v.near, v.tasks, v.cap, v.feasible) == (34, 18, 14, 0, 1)
    assert abs(v.delta - 0.028642301578401) < 1e-10
    assert set(pd.read_csv(OUT / "menu.csv").name) == set(menu)
    print(
        "Verified frozen trees, costs, 3 direct scalar LP comparisons, deadline bounds, matched holdouts, external endpoints and all schedules."
    )


if __name__ == "__main__":
    verify()
