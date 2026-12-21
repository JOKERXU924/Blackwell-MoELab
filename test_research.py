"""Offline checks for fresh runs and selected historical invariants."""
import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "research"
H = ROOT / "history"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf8").splitlines()]


class Research(unittest.TestCase):
    def test_manifest(self):
        records = table(ROOT / "manifest.csv")
        paths = set()
        for row in records:
            path = ROOT / row["file"]
            self.assertNotIn(path, paths)
            paths.add(path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"], path)
        for phase in [0, *range(5, 34)]:
            self.assertTrue(any(H / f"p{phase:02d}" in p.parents for p in paths), phase)

    def test_exports(self):
        data = ROOT / "exports/results"
        timings = table(data / "rss.csv")
        self.assertEqual(len(timings), 8)
        self.assertEqual(len({x["pid"] for x in timings}), 8)
        files = table(data / "file_sha256.csv")
        self.assertEqual(len(files), 9)
        self.assertEqual({r["sha256"] for r in files},
                         {"843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74"})
        for col in ["manifest_sha256", "source_index_sha256", "bytes"]:
            self.assertEqual(len({r[col] for r in files}), 1)
        tensors = table(data / "tensor_sha256.csv")
        self.assertEqual(len(tensors), 311)
        self.assertEqual(len({r["target"] for r in tensors}), 310)
        for row in tensors:
            self.assertEqual({row[r["name"]] for r in files}, {row["p02_saved"]})
        self.assertEqual(tensors[-1]["target"], "model.embed_tokens.weight")

    def test_experts(self):
        data = ROOT / "experts/results"
        lock = json.loads((H / "p11/source/lock.json").read_text())
        weights = dict(line.split()[::-1] for line in (data / "weights.sha256").read_text().splitlines())
        self.assertEqual(weights, lock["sha256"])
        stages = lines(data / "stages.jsonl")
        self.assertEqual(len(stages), 14)
        self.assertEqual({r["case"] for r in stages if r["case"].startswith("real")},
                         {f"real-{i}-{t}" for i in (0, 7, 15) for t in (5, 17, 65)})
        for r in stages:
            self.assertTrue(all(e["pass"] for e in r["errors"].values()))
            b = r["branch"]
            self.assertEqual(sum(r["counts"]), r["t"] * r["k"])
            self.assertEqual(Counter(b["expert_id"]), Counter(dict(enumerate(r["counts"]))))
            for j in range(r["t"] * r["k"]):
                self.assertEqual(b["permutation"][b["inverse_permutation"][j]], j)
                self.assertEqual(b["token_id"][j] * r["k"] + b["topk_slot"][j], j)
        fixtures = [row.split() for row in (data / "fixture.txt").read_text().splitlines()
                    if row and row[0].isdigit()]
        self.assertEqual({(int(k), int(g)) for k, g, err in fixtures if float(err) == 0},
                         {(k,g) for k in (71, 1024, 2048) for g in (16, 64)})
        for mode, layers in [("one", 1), ("all", 16)]:
            calls = json.loads((data / f"{mode}.json").read_text())["calls"]
            self.assertEqual({int(i) for i in calls}, set(range(layers)))
            self.assertGreaterEqual(min(calls.values()), 32)
            diff = json.loads((data / f"{mode}_diff.json").read_text())
            self.assertEqual(diff["first"], [])
            self.assertEqual(len(diff["steps"]), 32)
            self.assertTrue(all(r["metrics"]["pass"] and r["same"] for r in diff["steps"]))

    def test_historical_transport(self):
        transfers = lines(H / "p13/transfers.jsonl")
        self.assertEqual(len({r["key"] for r in transfers}), 96)
        self.assertEqual(len(transfers), 96)
        for row in transfers:
            self.assertFalse(row["different"] or row["error"])
            self.assertEqual(row["scheduled"], [1]*31)
            self.assertEqual(len(row["release"]), 1)
            self.assertEqual(len(row["done"]), 1)
            event = row["done"][0]
            self.assertEqual(event["key"], row["key"])
            self.assertEqual(event["backend"], "UCX")
            self.assertEqual(event["bytes"], 16777216)
            self.assertGreater(event["elapsed_us"], 0)

    def test_history(self):
        workers = json.loads((H / "p10/workers.json").read_text())
        counted = [x for x in workers if x["mode"] == "count"]
        self.assertEqual({x["rank"] for x in counted}, {0, 1})
        self.assertTrue(all(x["registrations"] == 1 and x["calls"] > 0 for x in counted))
        self.assertTrue(all(not x["registrations"] for x in workers if x["mode"] == "off"))
        for row in table(H / "p15/quality.csv"):
            self.assertAlmostEqual(float(row["ppl_quant"])/float(row["ppl_base"]), float(row["ratio"]))
        for row in table(H / "p16/cost.csv"):
            self.assertLessEqual(int(row["accepted"]), int(row["verified"]))
        gate = (H / "p24/final.log").read_text()
        self.assertIn("tp BLOCKED", gate)
        self.assertIn("apc BLOCKED", gate)
        replay = table(H / "p33/replay.csv")
        self.assertEqual(len(replay), 16)
        self.assertTrue(all(x["requests"] == "150" and x["forks"] == "0" for x in replay))
