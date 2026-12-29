"""Regenerate figures and tables for the extension, and check cross-file invariants."""

from optimal import ROOT, OUT
from fractions import Fraction
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ms = ROOT / "paper/ieee_composition_extended"
ms.mkdir(parents=True, exist_ok=True)


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def tex(key, rows):
    with open(ms / (key + ".tex"), "w", encoding="ascii") as f:
        for row in rows:
            f.write(" & ".join(map(str, row)) + r"\\" + "\n")


def pc(x):
    return f"{100 * x:.3f}"


o = read("optima")
f = (
    o[o.deadline == "3/4"]
    .pivot(index=["q", "cap"], columns="monotone", values="power")
    .sort_index()
)
assert (f[True] <= f[False] + 1e-10).all()
tex("games", [[q, c, pc(r[True]), pc(r[False])] for (q, c), r in f.iterrows()])
v = read("integrated")
s = read("schedules")
z = s[s.source == "ToxCast"].set_index("method")
t = v[v.source == "ToxCast"].set_index("method")
cert = o[(o.q == 15) & (o.cap == 2) & o.monotone].copy()
assert cert.power.is_monotonic_increasing
assert len(v) == 32 and len(s) == 56
rows = []
for u, r in cert.iterrows():
    m = "mon" + str(round(100 * float(Fraction(r.deadline))))
    rows.append(
        [
            m[3:],
            pc(r.power),
            pc(t.at[m, "near"]),
            pc(t.at[m, "false"]),
            f"{z.at[m, 'labels']:.1f}",
            f"{z.at[m, 'plates']:.2f}",
        ]
    )
tex("deadlines", rows)
b = read("error_bounds")
a = read("errors")
rows = []
for row in b.itertuples():
    block = a[
        (a.source == "ToxCast")
        & (a.kind == row.kind)
        & (a.loss == row.error)
        & (a.fp == 0)
    ].set_index("subset")
    rows.append(
        [
            row.kind.capitalize(),
            row.error,
            pc(row.worst_M),
            pc(row.robust_value),
            pc(block.at["at_null", "M"]),
            pc(block.at["near", "guarded_R"]),
        ]
    )
tex("stress_table", rows)
g = read("grids")
tex(
    "grid_table",
    [
        [
            r.grid.replace(" ", "").replace(",)", ")"),
            pc(r.risk),
            f"{100 * z.at[r.method, 'near']:.2f}",
            f"{z.at[r.method, 'labels']:.1f}",
        ]
        for r in g.itertuples()
    ],
)
assert (b.worst_M > 0.05).all() and (b.robust_value >= 0.05).all()
se = read("schedule_panels")
assert len(se) == 1680 * 28 and (se["labels"].between(0, 200)).all()
assert np.max(np.abs(s.merge(v, on=["source", "method"]).eval("near_x-near_y"))) < 0.04
mpl.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#657280",
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)
navy = "#253f66"
teal = "#00766c"
orange = "#b74710"
fig, (lft, rgt) = plt.subplots(1, 2, figsize=(7.1, 2.37), layout="constrained")
for m, color, mark, name in [
    ("mon", teal, "o", "Monotone randomized"),
    ("any", navy, "s", "Unrestricted shape"),
]:
    d = t[t.index.str.startswith(m)]
    lft.plot(
        z.loc[d.index, "labels"],
        100 * d.near,
        color=color,
        lw=1.2,
        marker=mark,
        markersize=3.7,
        label=name,
    )
lft.scatter(
    z.at["maximin", "labels"],
    100 * z.at["maximin", "near"],
    marker="D",
    s=19,
    c=orange,
    label="M, two batches before census",
)
for key, xy in [
    ("mon50", (-8, -11)),
    ("mon75", (3, -9)),
    ("mon90", (-21, 2)),
    ("mon95", (-21, 3)),
]:
    lft.annotate(
        key[3:] + "%",
        (z.at[key, "labels"], 100 * t.at[key, "near"]),
        xytext=xy,
        textcoords="offset points",
        color=teal,
        fontsize=7,
    )
lft.set(
    xlabel="Mean labels inspected per panel",
    ylabel="Near-quota detection (%)",
    ylim=(3, 83),
    xlim=(126, 170),
)
lft.set_title(
    "(a)  Detection and cost on ToxCast", loc="left", size=9, color=navy, weight="bold"
)
lft.legend(loc="upper left", frameon=False, fontsize=6.7)
for name, color, m in [("item", orange, "s"), ("group", navy, "o")]:
    d = b[b.kind == name]
    rgt.plot(
        [0, *d.error],
        [100 * 11919 / 262144, *list(100 * d.worst_M)],
        marker=m,
        ms=4,
        color=color,
        label="M, " + name + " loss",
        lw=1.3,
    )
rgt.axhline(5, color=teal, ls="--", lw=1, label="Nominal limit")
rgt.set(
    xlabel="Loss probability (%)",
    ylabel="Worst false-stop probability (%)",
    ylim=(2, 26),
    xticks=[0, 5, 10, 15, 20],
)
rgt.set_title(
    "(b)  Effect of unrecorded losses", loc="left", size=9, color=navy, weight="bold"
)
rgt.legend(loc="upper left", frameon=False, fontsize=7)
for ax in [lft, rgt]:
    ax.grid(axis="y", alpha=0.25)
fig.savefig(ms / "stress.pdf")
