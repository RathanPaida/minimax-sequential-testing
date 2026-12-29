"""Generate LaTeX rows from numerical results."""

from panels import OUT, HERE
import pandas as pd

dest = HERE.parent / "paper/ieee_composition"
dest.mkdir(exist_ok=True, parents=True)


def write(key, rows):
    with open(dest / (key + ".tex"), "w", encoding="ascii") as f:
        for row in rows:
            if row is None:
                f.write("\\midrule\n")
            else:
                f.write(" & ".join(map(str, row)) + "\\\\\n")


e = pd.read_csv(OUT / "exact.csv").set_index(["rule", "H", "d"]).probability
write(
    "certificate",
    [
        [j]
        + [
            f"{100 * e[k, h, j]:.3f}"
            for k, h in (
                ("original", 15),
                ("composition", 15),
                ("maximin", 15),
                ("maximin", 14),
            )
        ]
        for j in range(8)
    ],
)
s = pd.read_csv(OUT / "strata.csv")
rows = []
for src in ["Tox21", "ToxCast"]:
    if rows:
        rows.append(None)
    for key, label in [
        ("infeasible", "Infeasible"),
        ("near", "10--14 positives"),
        ("cap", "Cap only"),
        ("feasible", "Feasible"),
    ]:
        r = s[(s.source == src) & (s.stratum == key)].iloc[0]
        if r.panels:
            rows.append(
                [src, label, r.panels, r.tasks]
                + [
                    f"{100 * r[k]:.3f}" if key == "feasible" else f"{100 * r[k]:.2f}"
                    for k in ["single", "original", "later", "composition", "maximin"]
                ]
            )
write("transfer", rows)
m = pd.read_csv(OUT / "operating.csv").query('source=="ToxCast"').set_index("method")
rows = []
for key, label in [
    ("accept", "Acceptance only"),
    ("single", "Single look"),
    ("original", "Original"),
    ("later", "Later"),
    ("hyper", "Hypergeometric"),
    ("cs1", "CS $(1,1,1)$"),
    ("cs99", "CS $(99,1,1)$"),
    ("dense", "Dense scalar"),
    ("composition", "C"),
    ("maximin", "M"),
]:
    r = m.loc[key]
    rows.append(
        [
            label,
            f"{100 * r.power:.2f}",
            f"{100 * r.near_power:.2f}",
            f"{100 * r.false_stop:.3f}",
            f"{r.labels:.1f}",
        ]
    )
write("controls", rows)
b = pd.read_csv(OUT / "boundaries.csv").query("G==0")
rows = []
for k, q, c, label in [
    (15, 10, 1, "k15q10c1"),
    (20, 15, 2, "original"),
    (30, 20, 2, "k30q20c2"),
    (25, 15, 3, "k25q15c3"),
]:
    r = m.loc[label]
    cuts = b[(b.q == q) & (b.cap == c)].iloc[:4].cut.tolist()
    rows.append(
        [
            f"$({k},{q},{c})$",
            "$(" + ",".join(map(str, cuts)) + ")$",
            int(r.infeasible),
            f"{100 * r.power:.2f}",
            f"{100 * r.false_stop:.3f}",
        ]
    )
write("sensitivity", rows)
