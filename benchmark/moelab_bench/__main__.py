import argparse
import asyncio
import csv
import hashlib
import json
import math
import platform
import uuid
import sys
from pathlib import Path
from . import __version__
from .stats import summarize


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def positive(v):
    return type(v) in (int,float) and math.isfinite(v) and v > 0


def validate(kind,cfg,jobs=None):
    ints = ["warmup"] + (["inner","samples"] if kind == "gpu" else ["concurrency","requests","rounds"])
    if not all(type(cfg[k]) is int and cfg[k]>0 for k in ints):
        raise ValueError("positive integer required")
    if kind == "gpu":
        if set(cfg) != set(ints+["shapes","dtype","seed"]) or type(cfg["seed"]) is not int:
            raise ValueError("invalid GPU config")
        if cfg["dtype"] not in ("float32","float16","bfloat16"):
            raise ValueError("unsupported dtype")
        shapes = cfg["shapes"]
        if (not shapes or not all(len(s)==3 and all(type(x) is int and x>0 for x in s) for s in shapes)
                or len(set(map(tuple,shapes)))!=len(shapes)):
            raise ValueError("expected distinct positive M,N,K triples")
        return
    keys = ints+["mode","timing","endpoint","temperature","ignore_eos","timeout_s","slo_ms","max_lag_ms"]
    if cfg["mode"] == "open":
        keys.append("rate")
        if not positive(cfg["rate"]):
            raise ValueError("invalid rate")
    elif cfg["mode"] != "closed":
        raise ValueError("invalid load mode")
    if (set(cfg)!=set(keys) or cfg["timing"] not in ("usage","ids") or
            cfg["endpoint"] not in ("completions","chat/completions") or
            type(cfg["ignore_eos"]) is not bool or not positive(cfg["timeout_s"]) or
            not positive(cfg["max_lag_ms"]) or type(cfg["temperature"]) not in (float,int)
            or not 0 <= cfg["temperature"] <= 2 or set(cfg["slo_ms"])!={"ttft","tpot","e2e"}
            or not all(positive(x) for x in cfg["slo_ms"].values())):
        raise ValueError("invalid LLM configuration")
    if not jobs:
        raise ValueError("empty workload")
    for job in jobs:
        key = "prompt" if cfg["endpoint"]=="completions" else "messages"
        if set(job)!={key,"max_tokens"} or type(job["max_tokens"]) is not int or job["max_tokens"]<=0:
            raise ValueError("invalid workload fields")
        body = job[key]
        if key=="prompt":
            valid = isinstance(body,str) or (isinstance(body,list) and all(type(x) is int and x>=0 for x in body))
        else:
            valid = isinstance(body,list) and all(isinstance(m,dict) and set(m)=={"role","content"}
                and m["role"] in ("user","assistant","system") and isinstance(m["content"],str) for m in body)
        if not valid or not body:
            raise ValueError("invalid prompt or messages")


def report(folder):
    info = load(folder/"environment.json")
    raw = (folder/"samples.jsonl").read_bytes()
    cfg = load(folder/"config.json")
    if digest(raw)!=info["samples_sha256"] or digest((folder/"config.json").read_bytes())!=info["config_sha256"]:
        raise ValueError("changed samples or configuration")
    rows = [json.loads(s) for s in raw.splitlines()]
    return summarize(info["kind"],rows,cfg)


def main():
    p = argparse.ArgumentParser(description="MoELab benchmark and offline reporting")
    p.add_argument("--version",action="version",version=__version__)
    sub = p.add_subparsers(dest="kind",required=True)
    for kind in ("gpu","llm"):
        parser = sub.add_parser(kind)
        parser.add_argument("--config",type=Path,required=True)
        parser.add_argument("--out",type=Path,required=True)
        if kind=="gpu":
            parser.add_argument("--device",type=int,default=0)
        else:
            parser.add_argument("--jobs",type=Path,required=True)
            parser.add_argument("--base-url",required=True)
            parser.add_argument("--model",required=True)
    sub.add_parser("report").add_argument("directory",type=Path)
    args = p.parse_args()
    if args.kind=="report":
        print(json.dumps(report(args.directory),indent=2))
        return
    cfg = load(args.config)
    jobs = load(args.jobs) if args.kind=="llm" else None
    validate(args.kind,cfg,jobs)
    d = args.out
    d.mkdir(parents=True,exist_ok=False)
    dump(d/"config.json",cfg)
    env = dict(run_id=uuid.uuid4().hex[:16],version=__version__,kind=args.kind,python=platform.python_version(),
               platform=platform.system(),config_sha256=digest((d/"config.json").read_bytes()))
    raw = d/"samples.jsonl"
    try:
        with raw.open("x",encoding="utf8",newline="") as log:
            def emit(row):
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if jobs is not None:
                from .llm import run
                env.update(workload_sha256=digest(args.jobs.read_bytes()),model_sha256=digest(args.model.encode()))
                asyncio.run(run(cfg,jobs,args.base_url,args.model,env,emit))
            else:
                from .gpu import run
                run(cfg,args.device,env,emit)
        env["samples_sha256"] = digest(raw.read_bytes())
    finally:
        dump(d/"environment.json",env)
    results = report(d)
    dump(d/"summary.json",results)
    rows = [json.loads(s) for s in raw.read_bytes().splitlines()]
    with (d/"samples.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(results,indent=2))
    if jobs is not None and any(r["ok"]!=r["attempted"] or not r["schedule_ok"] for r in results):
        sys.exit(2)


if __name__=="__main__":
    main()
