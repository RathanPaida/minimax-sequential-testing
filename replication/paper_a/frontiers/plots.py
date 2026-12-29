"""Plot exact-cost slices and all the evaluated grid frontiers."""

from grid import OUT, ROOT
from envelope import menu
import pandas as pd
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

dest = ROOT / "paper/ieee_frontier"
dest.mkdir(exist_ok=True, parents=True)
mpl.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 8,
        "axes.titlecolor": "#172d48",
        "xtick.color": "#344256",
        "ytick.color": "#344256",
    }
)


def upper(z):
    a = []
    for x, y in sorted(zip(z.labels, z.power)):
        if a and abs(a[-1][0] - x) < 1e-7:
            if a[-1][1] >= y:
                continue
            a.pop()
        while len(a) > 1:
            p, r = a[-2]
            u, v = a[-1]
            if (y - v) * (u - p) < (v - r) * (x - u):
                break
            a.pop()
        a.append((x, y))
    return np.array(a).T


def emit(key, rows):
    (dest / (key + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r"\\" + "\n" for row in rows),
        encoding="ascii",
    )


colors = ["#97511f", "#006e72"]
styles = ["--", "-"]
ms = ["scalar", "composition"]


def plot(ax, z):
    for m, c, ls in zip(ms, colors, styles):
        x, y = upper(z[z["mode"] == m])
        ax.plot(x, 100 * y, color=c, ls=ls, lw=1.6)
    ax.grid(axis="y", color="#d8dfe7", lw=0.55)
    ax.tick_params(length=0, pad=3)


def main():
    df = pd.concat(pd.read_csv(OUT / "curves" / (k + ".csv")) for k in menu)
    assert df.worst.max() <= 0.05 + 1e-12 and max(abs(df.average - 0.00345)) < 1e-8
    assert df.envelope_error.max() < 0.000451 and df.pricing_gap.max() < 3.01e-8
    fig, axes = plt.subplots(6, 3, figsize=(7, 8.2), sharex=True, sharey=True)
    lines = [Line2D([], [], lw=1.75, color=c, ls=ls) for c, ls in zip(colors, styles)]
    rows = []
    for ax, (k, g) in zip(axes.flat, menu.items()):
        z = df[df.schedule == k]
        plot(ax, z)
        ax.set_title(", ".join(str(5 * p) for p in g) + "%", loc="left", pad=1)
        ax.set_xlim(155, 201)
        ax.set_ylim(-2, 78)
        ax.set_xticks([160, 170, 180, 190, 200])
        ax.set_yticks([0, 25, 50, 75])
        a = [k, "-".join(map(str, g))]
        for m in ms:
            x, y = upper(z[z["mode"] == m])
            a.extend(
                [
                    x.min(),
                    x.max(),
                    y.max(),
                    np.interp(185, x, y, left=np.nan, right=np.nan),
                ]
            )
        rows.append(a)
    fig.supylabel("Near-quota detection (%)", fontsize=9, x=0.01)
    fig.supxlabel("Expected labels per 200-item panel", fontsize=9, y=0.01)
    fig.legend(
        lines,
        ["Scalar history", "Composition"],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.94, bottom=0.065, wspace=0.17, hspace=0.39
    )
    fig.savefig(dest / "allgrids.pdf")
    plt.close(fig)
    summary = pd.DataFrame(
        rows,
        columns=["name", "grid"]
        + [m + "_" + column for m in ms for column in ["min", "max", "peak", "at185"]],
    )
    summary.to_csv(OUT / "menu.csv", index=False)
    print(summary[["name", "scalar_at185", "composition_at185"]].to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.55))
    plot(axes[0], df[df.schedule == "six"])
    axes[0].set_title("(a)  Six inspection times", loc="left")
    axes[0].set_ylabel("Near-quota detection (%)")
    axes[0].set_xlabel("Expected labels")
    axes[0].set_ylim(0, 80)
    axes[0].axvline(185, lw=0.7, color="#737e8c", ls=":")
    plot(axes[1], df)
    axes[1].set_ylim(0, 80)
    axes[1].set_title("(b)  Randomize over 18 schedules", loc="left")
    axes[1].set_xlabel("Expected labels")
    fig.legend(
        lines,
        ["Scalar history", "Composition"],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.77, bottom=0.21, wspace=0.22)
    fig.savefig(dest / "frontiers.pdf")
    plt.close(fig)
    pairs = []
    for name in ["pair", "late95", "six", "all"]:
        z = df if name == "all" else df[df.schedule == name]
        sx, sy = upper(z[z["mode"] == "scalar"])
        cx, cy = upper(z[z["mode"] == "composition"])
        xx = np.unique(np.r_[sx, cx, 165, 170, 175, 180, 185, 190, 195])
        for h in xx:
            if max(sx.min(), cx.min()) <= h <= min(sx.max(), cx.max()):
                s = np.interp(h, sx, sy)
                c = np.interp(h, cx, cy)
                pairs.append(
                    dict(grid=name, labels=h, scalar=s, composition=c, gap=c - s)
                )
    v = pd.DataFrame(pairs)
    v.to_csv(OUT / "hulls.csv", index=False)
    print(v.query("grid=='all' and labels in (165,170,175,180,185,190,195)").round(6))
    print(v.groupby("grid").gap.agg(["min", "max"]))
    d = pd.read_csv(OUT / "extended_delay.csv").pivot(
        index=["q", "cap", "grid", "weight"], columns="mode", values="value"
    )
    d["gain"] = d.composition - d.advance
    assert len(d) == 90 and min(d.gain) > -1e-7
    m = d.groupby(["q", "cap", "grid"]).gain.max().unstack()
    emit(
        "delays",
        [
            [q, c]
            + [
                f"{max(0, 100 * r[j]):.3f}"
                for j in ("10-15", "10-12-15", "10-15-17-18-19")
            ]
            for (q, c), r in m.iterrows()
        ],
    )
    y = pd.read_csv(OUT / "transfer.csv")
    emit(
        "balanced",
        [
            [
                r.looks,
                "Frozen" if r.analysis == "frozen" else "Adjusted",
                "S" if r.mode == "scalar" else "Cmp",
                f"{r.labels:.2f}",
                f"{r.risk * 100:.3f}",
                f"{r.power * 100:.2f}",
            ]
            for r in y.sort_values(
                ["looks", "analysis", "mode"], ascending=[True, True, False]
            ).itertuples()
        ],
    )


if __name__ == "__main__":
    main()
