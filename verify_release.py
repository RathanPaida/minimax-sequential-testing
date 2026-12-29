"""Verify the distributed files without installing the analysis environment."""
import hashlib
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    manifest = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    failures = 0
    for line in manifest:
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            print(f"Missing or invalid path: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            print(f"Checksum mismatch: {name}")
        else:
            continue
        failures += 1
    print(f"Checked {len(manifest)} files, {failures} failures.")
    return int(bool(failures) or not manifest)


if __name__ == "__main__":
    sys.exit(main())
