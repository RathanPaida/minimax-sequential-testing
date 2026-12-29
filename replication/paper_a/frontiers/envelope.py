"""Support-line envelope at matched average and uniform false-stop risk."""

from grid import Trial, OUT
from scalar import Trees
import pandas as pd
import sys
import time
import gc
from schedules import grids

menu = dict(grids)
for z in [10, 12, 14, 15, 16, 17, 18, 19]:
    menu["terminal" + str(z)] = (10, z) if z != 10 else (10,)
menu.update(full=(10, 15, 17, 18, 19), six=(10, 12, 15, 17, 18, 19))
# Duplicate checkpoint sets are solved only once.
menu = {
    k: v for j, (k, v) in enumerate(menu.items()) if v not in list(menu.values())[:j]
}


def curve(name, grid, kind):
    t = Trees(grid) if kind == "scalar" else Trial(grid, kind)
    t.archive()
    p, s, r = t.metrics(t.cast)
    points = []
    maxerr = []

    def opt(obj):
        x = t.fit(obj, [(r, 0.345)])[: t.m]
        point = (s @ x, p @ x, r @ x, max(t.risk @ x), getattr(t, "gap", 0.0))
        points.append(point)
        return point

    a, b = opt(-s / 100), opt(s / 100)

    def segment(left, right, depth=0):
        ds = right[0] - left[0]
        if ds < 1e-7:
            return
        slope = (right[1] - left[1]) / ds
        mid = opt(p - slope * s)
        err = mid[1] - left[1] - slope * (mid[0] - left[0])
        if err > 0.00045:
            assert depth < 50 and left[0] < mid[0] < right[0], (
                name,
                kind,
                left,
                mid,
                right,
            )
            segment(left, mid, depth + 1)
            segment(mid, right, depth + 1)
        else:
            maxerr.append(err)

    segment(a, b)
    for budget in [180, 185, 190]:
        if a[0] + 0.0001 < 200 - budget < b[0] - 0.0001:
            x = t.fit(p, [(r, 0.345), (s, 200 - budget)])[: t.m]
            points.append(
                (s @ x, p @ x, r @ x, max(t.risk @ x), getattr(t, "gap", 0.0))
            )
    rows = [
        dict(
            schedule=name,
            grid="-".join(map(str, grid)),
            mode=kind,
            labels=200 - u,
            power=v,
            average=f / 100,
            worst=w,
            pricing_gap=gap,
            envelope_error=max(maxerr),
        )
        for u, v, f, w, gap in points
    ]
    df = pd.DataFrame(rows).sort_values("labels")
    print(
        name,
        kind,
        len(df),
        round(df.labels.min(), 3),
        round(df.power.max(), 5),
        round(df.loc[abs(df.labels - 185) < 1e-6, "power"].max(), 6),
        flush=True,
    )
    return df


if __name__ == "__main__":
    tic = time.time()
    todo = sys.argv[1:] or list(menu)
    for name in todo:
        dfs = []
        for kind in ["composition", "scalar"]:
            dfs.append(curve(name, menu[name], kind))
            gc.collect()
        dest = OUT / "curves"
        dest.mkdir(exist_ok=True)
        pd.concat(dfs).to_csv(dest / (name + ".csv"), index=False)
        print(round(time.time() - tic, 1), flush=True)
