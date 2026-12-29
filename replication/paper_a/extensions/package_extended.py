"""Package the extended study, check both archives and reproduce its numerical outputs."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ext = Path(__file__).resolve().parent
study = ext.parent
root = study.parent
data = root / "runs/paper_a"
ms = root / "paper/ieee_composition_extended"
sys.path.insert(0, str(study))
from package import zipit  # noqa: E402


def package():
    zipit(
        "Paper_A_Extended_LaTeX.zip",
        [p for p in ms.iterdir() if p.suffix in {".tex", ".pdf", ".md"}],
        ms,
    )
    code = [
        p
        for folder in (study, ext)
        for p in folder.iterdir()
        if p.suffix in {".py", ".md", ".txt"} or p.name == ".gitattributes"
    ]
    tables = [
        p
        for folder in (data, data / "extensions")
        for p in folder.iterdir()
        if p.suffix in {".json", ".csv"}
    ]
    zpath = zipit("Paper_A_Extended_Replication.zip", code + tables, root)
    if "--pack-only" in sys.argv:
        return
    with tempfile.TemporaryDirectory() as work:
        d = Path(work)
        archives = [data / n for n in ("tox21.csv.gz", "toxcast_data.csv.gz")]
        raw = all(f.is_file() for f in archives)
        inputs = {"neighbors.csv", "lock.json"}
        if not raw:
            inputs.update(["panels.json", "sources.csv", "available.csv"])
        with zipfile.ZipFile(zpath) as z:
            for p in code + [f for f in tables if f.name in inputs]:
                z.extract(p.relative_to(root).as_posix(), d)
        if raw:
            for f in archives:
                shutil.copyfile(f, d / f.relative_to(root))
        subprocess.run(
            [
                sys.executable,
                "paper_a/extensions/rebuild_extended.py",
                "--raw" if raw else "--base",
            ],
            cwd=d,
            check=True,
        )
        checks = [p for p in tables if p.name not in inputs]
        checks.extend(
            ms / (n + ".tex")
            for n in (
                "sensitivity",
                "controls",
                "transfer",
                "certificate",
                "games",
                "deadlines",
                "stress_table",
                "grid_table",
            )
        )
        for f in checks:
            if (d / f.relative_to(root)).read_text(encoding="utf-8") != f.read_text(
                encoding="utf-8"
            ):
                raise ValueError(f"Reproduction differs for {f}")
        print(
            f"Reproduced {len(checks)} files in a clean directory. Local raw archives used: {raw}"
        )


if __name__ == "__main__":
    package()
