"""Bundle the study and check its outputs after clean extraction."""

from pathlib import Path
import sys
import subprocess
import tempfile
import zipfile

new = Path(__file__).resolve().parent
study = new.parent
root = study.parent
data = root / "runs/paper_a"
article = root / "paper/ieee_frontier"
sys.path.insert(0, str(study))
from package import zipit  # noqa: E402

if __name__ == "__main__":
    zipit(
        "Paper_A_Frontier_LaTeX.zip",
        [p for p in article.iterdir() if p.suffix in {".tex", ".pdf", ".md"}],
        article,
    )
    code = [
        f
        for d in [study, study / "extensions", study / "sequential", new]
        for f in d.iterdir()
        if f.suffix in {".md", ".csv", ".py", ".txt"} or f.name == ".gitattributes"
    ]
    tables = [
        p
        for d in [
            data,
            data / "extensions",
            data / "sequential",
            data / "frontiers",
            data / "frontiers/curves",
        ]
        for p in d.iterdir()
        if p.suffix in {".csv", ".json"}
    ]
    z = zipit("Paper_A_Frontier_Replication.zip", code + tables, root)
    if "--verify" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            regenerated = [
                data / "frontiers" / p
                for p in [
                    "bounds.csv",
                    "external.csv",
                    "external_scores.csv",
                    "hulls.csv",
                    "menu.csv",
                ]
            ]
            with zipfile.ZipFile(z) as archive:
                for f in code + tables:
                    if f not in regenerated:
                        archive.extract(f.relative_to(root).as_posix(), work)
            subprocess.run(
                [sys.executable, "paper_a/frontiers/rebuild.py", "--quick"],
                cwd=work,
                check=True,
            )
            for f in regenerated + [
                article / p for p in ["balanced.tex", "delays.tex"]
            ]:
                assert (work / f.relative_to(root)).read_text(
                    encoding="utf8"
                ) == f.read_text(encoding="utf8"), f.name
            for p in ("allgrids.pdf", "frontiers.pdf"):
                assert (work / "paper/ieee_frontier" / p).stat().st_size > 2000
            print(
                "Clean checks passed for exact external replay, structural table, curves, checks and figures."
            )
