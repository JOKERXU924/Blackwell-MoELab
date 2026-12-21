"""Audit static-slot lifecycle traces on CPU, including pending cancellation."""
import csv
import hashlib
import re
import unittest
from pathlib import Path

KV = Path(__file__).resolve().parent / "kv"
DATA = KV / "results"


class Lifecycle(unittest.TestCase):
    def test_build_inputs(self):
        manifest = (DATA / "environment.txt").read_text()
        for path in [*KV.glob("*.cpp"), KV / "requests.hpp", KV / "audit.awk",
                     KV / "reproduce.sh", KV / "CMakeLists.txt",
                     *(KV / "../engine" / f for f in
                       ("model.cu", "model.hpp", "weights.cpp", "CMakeLists.txt"))]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertIn(f"{digest}  {path.relative_to(KV).as_posix()}\n", manifest)
        self.assertIn("843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74  -", manifest)

    def test_retirement(self):
        for label, rounds in (("smoke", 1), ("stress", 40), ("memcheck", 2)):
            with self.subTest(label=label):
                with (DATA / (label + ".csv")).open(newline="") as f:
                    rows = list(csv.DictReader(f))
                phases = {row.pop("phase"): {k: int(v) for k, v in row.items()}
                          for row in rows}
                self.assertEqual(len(phases), len(rows))
                weights = phases["weights"]
                self.assertEqual(weights["device_bytes"], 2384199680)
                for r in rows:
                    self.assertLessEqual(int(r["committed_bytes"]), int(r["logical_bytes"]))
                    self.assertLessEqual(int(r["logical_bytes"]), int(r["kv_reserved"]))
                released = phases["released_0"]
                self.assertEqual([released[k] for k in ("owners", "retiring", "pending")], [2, 1, 1])
                self.assertGreater(released["pinned"], 0)
                for n in range(rounds):
                    self.assertEqual(phases[f"prefill_{n}"]["owners"], 3)
                for key in ["churn_drained", *(f"drained_{n}" for n in range(rounds))]:
                    row = phases[key]
                    for field in ("owners", "retiring", "pending", "logical_bytes",
                                  "committed_bytes", "pinned"):
                        self.assertEqual(row[field], 0)
                    self.assertEqual((row["streams"], row["events"]), (3, 3))
                    self.assertEqual(row["kv_reserved"], 3 * 24 * 2 * 28 * 1024 * 4)
                    self.assertEqual(row["device_bytes"], weights["device_bytes"] + row["kv_reserved"])
                self.assertEqual(phases["after_pool"]["device_bytes"], weights["device_bytes"])
                for k, v in phases["final"].items():
                    if k not in ("gpu_used", "cuda_pool_reserved", "cuda_pool_used"):
                        self.assertEqual(v, 0)
                log = (DATA / (label + ".txt")).read_text()
                self.assertIn(f"seed=20261215 rounds={rounds} ", log)
                final = re.search(r"PASS checks=(\d+) KV_bytes=(\d+) logits_elements=(\d+) final_resources=0", log)
                self.assertIsNotNone(final)
                checks, size, elements = map(int, final.groups())
                self.assertGreater(size, 0)
                self.assertEqual(elements, checks * 151936)
        sanitizer = (DATA / "sanitizer.txt").read_text()
        self.assertIn("ERROR SUMMARY: 0 errors", sanitizer)
        self.assertIn("LEAK SUMMARY: 0 bytes leaked", sanitizer)
