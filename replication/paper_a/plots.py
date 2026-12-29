"""Vector figures for the paper, built entirely from the supplied tables."""

from panels import OUT, HERE
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

dest = HERE.parent / "paper/ieee_composition"
dest.mkdir(parents=True, exist_ok=True)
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
gray = "#687684"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.08, 2.45), layout="constrained")
f = pd.read_csv(OUT / "frontier.csv")
a.scatter(100 * f.average, 100 * f.uninspected, s=4, c="#bccad4", lw=0)
u = f[f.efficient].sort_values("average")
a.plot(u.average * 100, u.uninspected * 100, "o-", ms=4, lw=1, color=navy)
for k, lab, c, off in [
    ("original", "Original", gray, (-32, 6)),
    ("later", "Later", gray, (5, -9)),
    ("composition", "C", orange, (-12, 2)),
    ("maximin", "M", teal, (-13, 2)),
]:
    r = f[f.labels == k].iloc[0]
    a.scatter(100 * r.average, 100 * r.uninspected, s=19, color=c, zorder=4)
    a.annotate(
        lab,
        (100 * r.average, 100 * r.uninspected),
        xytext=off,
        textcoords="offset points",
        color=c,
        weight="bold",
    )
a.set(
    xlabel="Mean rejection probability (%)",
    ylabel="Expected tag range left (%)",
    ylim=(-0.25, 7.6),
    xlim=(-0.5, 22),
)
a.set_title("(a)  All valid policies", loc="left", size=9, weight="bold", color=navy)
e = pd.read_csv(OUT / "exact.csv")
for k, lab, c, m in [
    ("original", "Original", gray, "v"),
    ("later", "Later", navy, "s"),
    ("composition", "C", orange, "^"),
    ("maximin", "M", teal, "o"),
]:
    r = e[(e.rule == k) & (e.H == 14)]
    b.plot(r.d, 100 * r.probability, marker=m, color=c, lw=1.15, ms=4, label=lab)
b.set_title(
    "(b)  One positive short of the quota",
    loc="left",
    size=9,
    weight="bold",
    color=navy,
)
b.set(
    xlabel="Groups contributing two positives",
    ylabel="Early rejection (%)",
    xticks=range(8),
    ylim=(0, 9.6),
)
b.legend(
    loc="upper center",
    ncol=4,
    frameon=False,
    handlelength=1.35,
    columnspacing=0.9,
    fontsize=7.4,
)
for ax in (a, b):
    ax.grid(axis="y", alpha=0.3)
fig.savefig(dest / "frontier.pdf")
plt.close(fig)
v = pd.read_csv(OUT / "operating.csv")
fig, ax = plt.subplots(figsize=(3.48, 2.26), layout="constrained")
methods = ["accept", "original", "composition", "maximin", "batched"]
y = np.arange(len(methods))
for src, col, off, marker in [
    ("Tox21", orange, -0.12, "s"),
    ("ToxCast", teal, 0.12, "o"),
]:
    r = v[v.source == src].set_index("method").loc[methods]
    ax.scatter(r.plates, y + off, s=17, color=col, label=src, marker=marker, zorder=3)
    ax.hlines(y + off, 3, r.plates, color=col, lw=1.1)
ax.axvline(3, ls="--", lw=0.95, color=navy)
ax.set(
    yticks=y,
    yticklabels=["Accept only", "Original", "C", "M", "M, batched"],
    xlabel="Mean plates per 200-item panel",
    xlim=(2.1, 5.24),
    ylim=(4.48, -1.17),
)
ax.legend(
    ncol=2,
    frameon=False,
    loc="upper right",
    fontsize=7.5,
    handletextpad=0.1,
    columnspacing=0.7,
)
ax.grid(axis="y", alpha=0.2)
fig.savefig(dest / "plates.pdf")
