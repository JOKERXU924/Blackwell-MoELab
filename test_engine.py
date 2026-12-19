"""Offline release checks. No CUDA or model installation is needed."""
import contextlib
import csv
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from engine.audit import verify
from engine.summarize import summarize

ENGINE = Path(__file__).resolve().parent / "engine"
RESULTS = ENGINE / "results"


class EngineRelease(unittest.TestCase):
    def test_pins(self):
        plan = json.loads((ENGINE / "plan.json").read_bytes())
        self.assertEqual(plan["spec_sha256"], hashlib.sha256((ENGINE / "spec.json").read_bytes()).hexdigest())
        self.assertEqual(plan["revision"], json.loads((ENGINE / "spec.json").read_bytes())["revision"])
        for line in (RESULTS / "environment.txt").read_text(encoding="utf8").splitlines():
            if len(line) > 66 and line[64:66] == "  ":
                self.assertEqual(hashlib.sha256((ENGINE / line[66:]).read_bytes()).hexdigest(), line[:64])

    def test_accuracy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify(RESULTS)
        with (RESULTS / "report/errors.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 19779)
        self.assertEqual(sum(int(x["elements"]) for x in rows), 95866304)
        self.assertTrue(all(int(x["failed"]) == 0 and float(x["max_excess"]) <= 0 for x in rows))

    def test_timing_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(1, 4):
                path = root / f"r{i}"
                path.mkdir()
                shutil.copy(RESULTS / path.name / "raw.csv", path)
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(root)
            with (root / "summary.csv").open() as a, (RESULTS / "summary.csv").open() as b:
                observed, expected = list(csv.reader(a)), list(csv.reader(b))
            self.assertEqual(len(observed), 161)
            self.assertEqual(len(expected), len(observed))
            for x, y in zip(observed[1:], expected[1:]):
                self.assertEqual(x[:5], y[:5])
                for i in range(5, 8):
                    self.assertAlmostEqual(float(x[i]), float(y[i]))
            with (root / "r1/raw.csv").open("a") as f:
                f.write((RESULTS / "r1/raw.csv").read_text().splitlines()[1] + "\n")
            with self.assertRaises(ValueError):
                summarize(root)
