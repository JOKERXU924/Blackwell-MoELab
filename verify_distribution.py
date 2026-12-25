"""Verify v0.6.0 publication inventory in a checkout or an extracted source archive."""
import csv
import hashlib
import subprocess
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parent
    inventory = root / "FILE_REVIEW.csv"
    seen = set()
    with inventory.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            name = r["file"]
            path = root / name
            if name in seen or path.is_symlink() or root not in path.resolve().parents:
                raise ValueError(name)
            seen.add(name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(f"Digest mismatch in {name}")
            if not all(r.values()):
                raise ValueError(f"Incomplete inventory record for {name}")
    if (root / ".git").exists():
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        tracked = set(files.decode().rstrip("\0").split("\0"))
        diff = tracked.symmetric_difference(seen | {inventory.name})
        if diff:
            raise ValueError(f"Inventory mismatch {sorted(diff)}")
    print(f"Verified {len(seen)} release files")


if __name__ == "__main__":
    verify()
