"""Check public data boundaries and integrity of linked evidence."""
import csv
import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "research/history"


class PublicData(unittest.TestCase):
    def test_aliases(self):
        ids = set()
        procs = set()
        for p in (ROOT / "research").rglob("*"):
            if "runs" in p.parts or not p.is_file():
                continue
            if p.suffix == ".csv":
                with p.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if "pid" in (reader.fieldnames or []):
                        procs.update(r["pid"] for r in reader)
            if p.name == "transfers.jsonl":
                for line in p.read_text().splitlines():
                    procs.update(e["pid"] for e in json.loads(line)["done"])
            if p.suffix in (".csv", ".json", ".jsonl"):
                data = p.read_bytes()
                self.assertIsNone(re.search(rb"cmpl-[0-9a-f]{32}|GPU-[0-9a-f]{8}-", data), p)
                ids.update(re.findall(rb"request-\d{5}", data))
        self.assertEqual(len(ids), 1251)
        self.assertEqual(len(procs), 20)
        self.assertTrue(all(re.fullmatch(r"process-\d{3}", x) for x in procs))

    def test_corpus(self):
        path = HISTORY / "p15/source"
        for row in (path / "plan.sha256").read_text().splitlines():
            digest, name = row.split()
            self.assertEqual(hashlib.sha256((path / name).read_bytes()).hexdigest(), digest)
        ids = json.loads((path / "inputs.json").read_text())
        self.assertEqual(len(ids), 16)
        self.assertEqual(sum(len(x) - 1 for x in ids), 846)
        self.assertTrue(all(x[-1] == 50279 for x in ids))

    def test_limits(self):
        with (HISTORY / "p33/points.csv").open(newline="") as f:
            rows = {x["rate"]: x for x in csv.DictReader(f)
                    if x["phase"] == "confirm" and x["arm"] == "local"}
        self.assertEqual((rows["15"]["full_good"], rows["16"]["full_good"]), ("300", "93"))
        self.assertEqual(rows["16"]["sustainable"], "False")
        with (HISTORY / "p16/greedy.csv").open(newline="") as f:
            missed = {x["key"] for x in csv.DictReader(f) if x["equal"] == "False"}
        self.assertTrue({"boundary-0", "short-0"}.issubset(missed))
