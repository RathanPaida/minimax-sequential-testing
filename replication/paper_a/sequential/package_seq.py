"""Verify distribution files, optionally repeat the sequential study after extraction."""

from pathlib import Path
import sys
import subprocess
import tempfile
import zipfile

seq = Path(__file__).resolve().parent
study = seq.parent
root = study.parent
data = root / "runs/paper_a"
article = root / "paper/ieee_sequential"
sys.path.insert(0, str(study))
from package import zipit  # noqa: E402

if __name__ == "__main__":
    zipit(
        "Paper_A_Sequential_LaTeX.zip",
        [x for x in article.iterdir() if x.suffix in {".tex", ".md", ".pdf"}],
        article,
    )
    code = [
        f
        for loc in [study, study / "extensions", seq]
        for f in loc.iterdir()
        if f.suffix in {".md", ".txt", ".py", ".csv"} or f.name == ".gitattributes"
    ]
    aggregates = [
        f
        for loc in [data, data / "extensions", data / "sequential"]
        for f in loc.iterdir()
        if f.suffix in {".json", ".csv"}
    ]
    path = zipit("Paper_A_Sequential_Replication.zip", code + aggregates, root)
    if "--verify" in sys.argv:
        with tempfile.TemporaryDirectory() as work:
            d = Path(work)
            outputs = [
                f
                for f in aggregates
                if f.parent == data / "sequential" and f.name != "kinase.csv"
            ]
            with zipfile.ZipFile(path) as z:
                for f in code + aggregates:
                    if f not in outputs:
                        z.extract(f.relative_to(root).as_posix(), d)
            subprocess.run(
                [sys.executable, "paper_a/sequential/rebuild_seq.py"], cwd=d, check=True
            )
            outputs.extend(
                article / (name + ".tex") for name in ("timing", "equal", "blocked")
            )
            for f in outputs:
                if (d / f.relative_to(root)).read_text(encoding="utf8") != f.read_text(
                    encoding="utf8"
                ):
                    raise ValueError(f"Clean replication differs for {f.name}")
            print("Clean replication matched", len(outputs), "artifacts")
