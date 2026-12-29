"""Package the article and aggregate replication inputs separately, then test a clean extraction."""

from pathlib import Path
import hashlib
import zipfile
import tempfile
import subprocess
import sys
import shutil

root = Path(__file__).resolve().parents[1]
paper = root / "paper"
ms = paper / "ieee_composition"
study = root / "paper_a"
out = root / "runs/paper_a"


def zipit(name, files, base):
    path = paper / name
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        listing = []
        for f in sorted(files):
            label = f.relative_to(base).as_posix()
            archive.write(f, label)
            listing.append(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + label)
        archive.writestr("SHA256SUMS.txt", "\n".join(listing) + "\n")
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for line in z.read("SHA256SUMS.txt").decode().splitlines():
            digest, key = line.split("  ", 1)
            assert digest == hashlib.sha256(z.read(key)).hexdigest()
    print(path.name, len(files), path.stat().st_size, flush=True)
    return path


if __name__ == "__main__":
    article = zipit(
        "Paper_A_IEEE_LaTeX.zip",
        [p for p in ms.iterdir() if p.suffix in {".tex", ".pdf", ".md"}],
        ms,
    )
    files = [
        p
        for p in study.iterdir()
        if p.suffix in {".py", ".md", ".txt"} or p.name == ".gitattributes"
    ]
    files += [p for p in out.iterdir() if p.suffix in {".json", ".csv"}]
    replication = zipit("Paper_A_Replication.zip", files, root)
    with tempfile.TemporaryDirectory() as work:
        d = Path(work)
        with zipfile.ZipFile(replication) as z:
            z.extractall(d)
        raw = []
        for f in out.glob("*.csv.gz"):
            shutil.copyfile(f, d / f.relative_to(root))
            raw = ["--raw"]
        subprocess.run([sys.executable, "paper_a/rebuild.py"] + raw, cwd=d, check=True)
        checks = [
            f
            for f in files
            if f.parent == out and f.name not in ("neighbors.csv", "lock.json")
        ]
        checks += [
            ms / (n + ".tex")
            for n in ("sensitivity", "controls", "transfer", "certificate")
        ]
        for f in checks:
            assert (d / f.relative_to(root)).read_text(encoding="utf-8") == f.read_text(
                encoding="utf-8"
            ), f
        print(
            "Clean extraction comparison passed:",
            len(checks),
            "artifacts. Raw input stage:",
            bool(raw),
        )
