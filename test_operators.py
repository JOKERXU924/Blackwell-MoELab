"""Offline integrity checks for the published CUDA experiments."""
import csv
import hashlib
import math
import subprocess
import sys
import unittest
from pathlib import Path

OPS = Path(__file__).resolve().parent / "operators"
DATA = OPS / "results"


class OperatorRelease(unittest.TestCase):
    def test_measurements(self):
        for line in (DATA / "environment.txt").read_text().splitlines():
            digest, sep, name = line.partition("  ")
            if sep and len(digest) == 64:
                self.assertEqual(hashlib.sha256((OPS / name).read_bytes()).hexdigest(), digest, name)
        subprocess.run([sys.executable, str(OPS / "audit.py")], check=True)

    def test_gate(self):
        gate = DATA / "model_gate"
        self.assertEqual(hashlib.sha256((DATA / "fp/policy.txt").read_bytes()).hexdigest(),
                         (gate / "policy.sha256").read_text().split()[0])
        control = {}
        for label, expected in [("control", 0), ("fp_candidate", 117),
                                ("wmma_diagnostic", 69171531)]:
            keys = {}
            outside = total = logits = 0
            with (gate / (label + ".csv")).open(newline="") as f:
                for r in csv.DictReader(f):
                    key = r["case"], r["start"], r["name"]
                    self.assertNotIn(key, keys)
                    size = keys[key] = int(r["numel"])
                    total += size
                    bad = int(r["outside_fp32"])
                    self.assertTrue(0 <= bad <= size)
                    outside += bad
                    for metric in ("rmse", "max_abs"):
                        value = float(r[metric])
                        self.assertTrue(math.isfinite(value) and value >= 0)
                    if r["name"] == "logits":
                        self.assertGreaterEqual(int(r["top1_ref"]), 0)
                        self.assertEqual(r["top1_ref"], r["top1_test"])
                        logits += 1
            self.assertEqual((len(keys), total, logits, outside),
                             (19779, 95866304, 19, expected))
            if not control:
                control = keys
            self.assertEqual(keys, control)
