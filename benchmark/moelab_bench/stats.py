"""Offline aggregation. Times in raw LLM rows are relative monotonic ns."""
import math
from statistics import fmean
from collections import Counter


def distribution(values):
    a = sorted(x for x in values if x is not None)
    if not a:
        return {"n": 0}
    if not all(math.isfinite(x) and x >= 0 for x in a):
        raise ValueError("invalid time")
    def q(p):
        i = (len(a) - 1) * p
        j = int(i)
        return a[j] + (i - j) * (a[math.ceil(i)] - a[j])
    return dict(n=len(a), mean=fmean(a), p50=q(.5), p95=q(.95),
                p99=q(.99) if len(a) >= 100 else None)


def metrics(row):
    times = row["events"]
    stamps = [x[0] for x in times]
    n = row["output"]
    if (not stamps or n < 1 or row["input"] < 1 or
            not row["plan"] <= row["send"] <= stamps[0] <= stamps[-1] <= row["end"]
            or stamps != sorted(stamps)):
        raise ValueError("invalid success record")
    exact = row["timing"] == "ids"
    if exact and sum(e[1] for e in times) != n:
        raise ValueError("inconsistent token count")
    single = exact and all(e[1] == 1 for e in times)
    return dict(ttft=(stamps[0]-row["send"])/1e6,
                tpot=(stamps[-1]-stamps[0])/1e6/(n-1) if n > 1 and len(times)>1 else None,
                itl=[(b-a)/1e6 for a,b in zip(stamps, stamps[1:])] if single else [],
                e2e=(row["end"]-row["send"])/1e6)


def llm_summary(rows, cfg):
    total = cfg["requests"]
    if len(rows) != total or {r["i"] for r in rows} != set(range(total)):
        raise ValueError("incomplete request grid")
    if any(r["plan"] < 0 or r["send"] < r["plan"] or r["end"] < r["send"] for r in rows):
        raise ValueError("invalid clock order")
    elapsed = max(r["end"] for r in rows)/1e9
    ok = [r for r in rows if r["status"] == "ok"]
    measurements = [metrics(r) for r in ok]
    times = {k: distribution(m[k] for m in measurements) for k in ("ttft","tpot","e2e")}
    times["itl"] = distribution(v for m in measurements for v in m["itl"])
    times["lag"] = distribution((r["send"]-r["plan"])/1e6 for r in rows)
    slo = cfg["slo_ms"]
    good = sum(all((k=="tpot" and r["output"]==1) or (m[k] is not None and m[k] <= slo[k])
                   for k in slo) for m,r in zip(measurements,ok))
    prompt = sum(r["input"] for r in ok)
    out = sum(r["output"] for r in ok)
    lag_max = max(r["send"]-r["plan"] for r in rows)/1e6
    return dict(mode=cfg["mode"], round=rows[0]["round"], attempted=total, ok=len(ok),
                status=dict(Counter(r["status"] for r in rows)), seconds=elapsed,
                peak_inflight=max(r["inflight"] for r in rows), input_tokens=prompt,
                output_tokens=out, output_tps=out/elapsed, total_tps=(prompt+out)/elapsed,
                qps=len(ok)/elapsed, good=good, goodput=good/elapsed, slo_fraction=good/total,
                max_lag_ms=lag_max, schedule_ok=lag_max <= cfg["max_lag_ms"], latency_ms=times)


def summarize(kind, rows, cfg):
    if kind == "llm":
        if len(rows) != cfg["requests"] * cfg["rounds"]:
            raise ValueError("incomplete rounds")
        return [llm_summary([r for r in rows if r["round"] == n], cfg)
                for n in range(cfg["rounds"])]
    result = []
    for m,n,k in cfg["shapes"]:
        group = [r for r in rows if (r["m"],r["n"],r["k"]) == (m,n,k)]
        if len(group) != cfg["samples"] or {r["sample"] for r in group} != set(range(cfg["samples"])):
            raise ValueError("incomplete GPU grid")
        gpu = distribution(r["event_us"] for r in group)
        result.append(dict(m=m,n=n,k=k,event_us=gpu,wall_us=distribution(r["wall_us"] for r in group),
                           effective_tflops=2*m*n*k/gpu["p50"]/1e6))
    if len(rows) != len(result)*cfg["samples"]:
        raise ValueError("unexpected GPU samples")
    return result
