"""Write the three quantitative exhibits for the main article."""

from panels_seq import ROOT, OUT
import pandas as pd

dest = ROOT / "paper/ieee_sequential"
dest.mkdir(exist_ok=True, parents=True)


def write(key, rows):
    (dest / (key + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r"\\" + "\n" for row in rows),
        encoding="ascii",
    )


d = pd.read_csv(OUT / "delay.csv").pivot(index="weight", columns="mode", values="value")
write(
    "timing",
    [
        [f"{w:.2f}"]
        + [
            f"{100 * a:.3f}"
            for a in (
                v.scalar,
                v.advance,
                v.composition,
                v.composition - 0.05,
                max(0, v.composition - v.advance),
            )
        ]
        for w, v in d.iterrows()
    ],
)
m = pd.read_csv(OUT / "matched.csv")
d = m[m.source == "ToxCast"].pivot(index="budget", columns="mode", values="near")
write(
    "equal",
    [
        [b]
        + [
            f"{100 * a:.2f}"
            for a in (
                v.scalar,
                v.composition,
                v.scalar - 0.05,
                v.composition - 0.05,
                v.composition - v.scalar,
            )
        ]
        for b, v in d.iterrows()
    ],
)
d = pd.read_csv(OUT / "cap.csv")
write(
    "blocked",
    [
        [
            "Block" if v["style"] == "blocked" else "Shuffle",
            v.level,
            v["size"],
            v.raw,
            v.limited,
            v.targets,
            v.feasible,
        ]
        + [
            f"{100 * a:.2f}" if pd.notna(a) else "---"
            for a in (v.scalar, v.composition)
        ]
        for _, v in d.iterrows()
    ],
)
