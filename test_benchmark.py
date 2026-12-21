"""CPU-only tests for the benchmark framework and its recorded runs."""
import json
import hashlib
import unittest
from pathlib import Path

from benchmark.moelab_bench.__main__ import load, report, validate
from benchmark.moelab_bench.llm import Stream, ProtocolError, read_sse
from benchmark.moelab_bench.stats import distribution, metrics, llm_summary

ROOT = Path(__file__).resolve().parent / "benchmark"
EX = ROOT / "examples"


class Benchmark(unittest.TestCase):
    def test_examples(self):
        validate("gpu", load(EX / "gpu.json"))
        for mode in ("open","closed","chat"):
            jobs = load(EX / ("messages.json" if mode == "chat" else "jobs.json"))
            cfg = load(EX / (mode+".json"))
            validate("llm",cfg,jobs)
            with self.assertRaises(ValueError):
                validate("llm",dict(cfg,concurrency=0),jobs)
            with self.assertRaises(ValueError):
                validate("llm",dict(cfg,auth="sensitive"),jobs)
            with self.assertRaises(ValueError):
                validate("llm",cfg,[dict(jobs[0],max_tokens=-1)])

    def test_sse(self):
        async def payload():
            for s in [': keep alive','', 'data: {"choices":[{"delta":{"role":"assistant"}}]}','',
                      'data: {"choices":[{"delta":{"content":"Hello"}}]}','',
                      'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}','',
                      'data: {"choices":[],','data: "usage":{"prompt_tokens":8,"completion_tokens":3}}','',
                      'data: [DONE]','']:
                yield s.encode()+b"\r\n"
        stream = Stream("usage")
        # The fixture iterator is fully synchronous. No socket or event loop required.
        with self.assertRaises(StopIteration):
            read_sse(payload(),stream,0).send(None)
        self.assertEqual(stream.counts({"max_tokens":4}),(8,3))
        self.assertEqual(len(stream.events),1)
        stream.done = False
        with self.assertRaises(ProtocolError):
            stream.counts({"max_tokens":4})

    def test_multi_token_event(self):
        stream = Stream("ids")
        stream.feed('{"choices":[{"token_ids":[1,2]}]}',10_000_000)
        stream.feed('{"choices":[{"token_ids":[3],"finish_reason":"length"}]}',20_000_000)
        stream.feed('[DONE]',21_000_000)
        self.assertEqual(stream.counts({"prompt":[1],"max_tokens":3}),(1,3))
        row = dict(plan=0,send=0,events=stream.events,end=21_000_000,
                   timing="ids",input=1,output=3)
        self.assertEqual(metrics(row),dict(ttft=10,tpot=5,itl=[],e2e=21))
        stream.usage = dict(prompt_tokens=1,completion_tokens=2)
        with self.assertRaises(ProtocolError):
            stream.counts({"prompt":[1],"max_tokens":3})

    def test_slo_denominator(self):
        cfg = dict(load(EX / "open.json"),requests=4)
        rows = [dict(i=i,round=0,inflight=1,plan=0,send=0,end=1_000_000_000,
                     timing="ids",input=32,output=1,events=[[10,1]],status=s)
                for i,s in enumerate(["ok","timeout","rejected","ok"])]
        rows[3].update(output=2,events=[[400_000_000,2]],send=20_000_000)
        summary = llm_summary(rows,cfg)
        self.assertEqual((summary["slo_fraction"],summary["goodput"],summary["qps"]),(.25,1,2))
        self.assertFalse(summary["schedule_ok"])
        self.assertIsNone(distribution(range(99))["p99"])
        self.assertAlmostEqual(distribution(range(100))["p99"],98.01)
        with self.assertRaises(ValueError):
            llm_summary(rows[:-1],cfg)

    def test_public_samples(self):
        for suite in ("pilot","validated"):
            self.check_suite(suite)

    def check_suite(self,suite):
        for name in ("gpu1","gpu2","gpu3","open","closed","chat"):
            with self.subTest(name=name):
                d = ROOT / "results" / suite / name
                env = load(d / "environment.json")
                summary = report(d)
                config = "gpu" if name.startswith("gpu") else name
                if name=="open" and suite=="pilot":
                    config = "limited"
                self.assertEqual(load(d/"config.json"),load(EX / (config+".json")))
                self.assertEqual(summary,load(d / "summary.json"))
                if name.startswith("gpu"):
                    self.assertEqual(len(summary),4)
                    self.assertEqual(len(env["checks"]),4)
                    self.assertTrue(all(x["event_us"]["n"]==40 for x in summary))
                else:
                    jobs = EX / ("messages.json" if name=="chat" else "jobs.json")
                    self.assertEqual(hashlib.sha256(jobs.read_bytes()).hexdigest(),env["workload_sha256"])
                    for r in summary:
                        self.assertEqual(sum(r["status"].values()),r["attempted"])
                        self.assertEqual(r["ok"],r["attempted"])
                        if name=="open":
                            self.assertEqual(r["schedule_ok"],suite=="validated")
                        if name=="chat":
                            self.assertEqual(r["latency_ms"]["itl"]["n"],0)
                    for line in (d / "samples.jsonl").read_text().splitlines():
                        self.assertTrue(set(json.loads(line)).isdisjoint(
                            {"prompt","text","error","messages","url","token_ids","headers"}))
