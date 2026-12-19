"""Validate the complete release or a fresh operator run. Standard library only."""
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(value, name):
    if not value:
        raise ValueError(name)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def audit(run):
    run = Path(run).resolve()
    shapes = ROOT / "shapes.csv"
    check(hashlib.sha256(shapes.read_bytes()).hexdigest() ==
          "0034f48a215438a3be4f1101b06238f865bf7473b06a4233f1172141488a0ff0", "shape digest")
    catalog = {x["id"]: x for x in read(shapes)}
    check(Counter(x["set"] for x in catalog.values()) ==
          {"model": 32, "edge": 3, "holdout": 4}, "shape classes")
    for label, count, pairs in [("fp", 1038, 265), ("mixed", 234, 62)]:
        src = run / label
        checks = read(src / "check/check.csv")
        check(len(checks) == count, "input coverage")
        keys = set()
        for row in checks:
            key = tuple(row[x] for x in ("id", "offset", "input", "backend"))
            check(key not in keys and row["bad"] == "0", key)
            check(math.isfinite(float(row["max_abs"])), key)
            if row["input"] != "1":
                check(float(row["max_abs"]) == 0, key)
            keys.add(key)
        active = {(r["id"], r["backend"]) for r in checks if r["set"] != "padded"}
        check(len(active) == pairs and {i for i, _ in active} == catalog.keys(), "backend grid")
        check(len({(r["id"], r["offset"]) for r in checks if r["set"]=="padded"}) == 8,
              "padded cases")
        for tool in ("memcheck", "racecheck", "synccheck", "initcheck"):
            text = (src / tool / "log.txt").read_text()
            marker = "0 hazards displayed (0 errors, 0 warnings)" if tool == "racecheck" else "ERROR SUMMARY: 0 errors"
            check(marker in text, tool)
        for n in range(4):
            folder = src / f"r{n}"
            allowed = {(i,b) for i,b in active if n or catalog[i]["set"] != "holdout"}
            rounds = read(folder / "raw.csv")
            wanted = {(i,b,s) for i,b in allowed for s in range(30 if n else 11)}
            for r in rounds:
                key = (r["id"],r["backend"],int(r["sample"]))
                check(int(r["round"]) == n and int(r["inner"]) == (20 if n else 5), key)
                wanted.remove(key)
                for col in ("event_ms", "wall_ns"):
                    val = float(r[col])
                    check(math.isfinite(val) and val > 0, key)
            check(not wanted, "incomplete sampling grid")
            verify = read(folder / "check.csv")
            check(len(verify) == len(allowed) and
                  {(r["id"], r["backend"]) for r in verify if r["bad"] == "0"} == allowed,
                  "measurement correctness")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / label
            shutil.copy(shapes, tmp)
            for sub in ("check", "r0", "r1", "r2", "r3"):
                shutil.copytree(src / sub, dest / sub)
            for name in ("freeze.py", "stats.py"):
                subprocess.run([sys.executable, str(ROOT / name), label], check=True,
                               cwd=tmp, stdout=subprocess.DEVNULL)
            check(json.loads((dest / "frozen.json").read_text()) ==
                  json.loads((src / "frozen.json").read_text()), "frozen candidates")
            check((dest / "policy.txt").read_text() == (src / "policy.txt").read_text(), "policy")
            for filename in ("aggregate.csv","stats.csv","dispatch.csv","ablation.csv"):
                a,b = read(dest / filename),read(src / filename)
                check(len(a) == len(b), filename)
                for x,y in zip(a,b):
                    check(x.keys()==y.keys(),filename)
                    for k,v in x.items():
                        if y[k] != v:
                            check(math.isclose(float(v),float(y[k]),rel_tol=1e-10,abs_tol=1e-12),k)
        print(label, count, "checks,", pairs*90, "formal samples, policy and summaries OK")


if __name__ == "__main__":
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / "results")
