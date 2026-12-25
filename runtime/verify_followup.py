"""Recompute correctness totals, quality and timings from local evidence."""
import json,csv,math,statistics
from pathlib import Path
from collections import defaultdict
d=Path(__file__).resolve().parent/"followup"
def read(path):
    return json.loads((d/path).read_text())
def lines(path):
    return [json.loads(x) for x in (d/path).read_text().splitlines() if x.startswith("{")]
def check(name):
    r=read(name)
    assert len(r["rows"])==15
    assert all(x["top1"]==x["kv"][1]==x["logits"][1]==0 for x in r["rows"])
    assert not any(r["outside"].values())
    assert r["state"]["free"]==8 and r["state"]["reserved"]==0
    return r["state"]
for name in ("vanilla-q","vanilla-o"):
    check(name+".json")
for mode in ("awq","gptq","fp8ref","fp8tc","fp8mlp"):
    for policy in (["force","auto","off"] if mode in ("awq","gptq") else ["auto"]):
        s=check("checks/"+mode+"."+policy+".json")
        if mode in ("awq","gptq"):
            assert (s["w4_fused"]>0)==(policy!="off")
        else:assert s["fp8_calls"]==(588 if mode=="fp8mlp" else 1372)
    san=(d/"checks"/(mode+".san")).read_text()
    assert "0 bytes leaked" in san and "ERROR SUMMARY: 0 errors" in san
with (d/"ordered-final.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==19779 and all(float(x["max_abs"])==0 and x["top1_ref"]==x["top1_test"] for x in rows)
assert "custom launches 3388" in (d/"final-gate.txt").read_text()
wall=defaultdict(float)
calls=defaultdict(int)
for row in csv.DictReader((d/"ordered-times.csv").open()):
    if int(row["repeat"])>=0:
        key=int(row["backend"]),int(row["repeat"])
        wall[key]+=float(row["wall_ms"])
        calls[key]+=int(row["custom_calls"])
assert len(wall)==18 and all(calls[k]==(3388 if k[0] else 0) for k in wall)
print("Replay ms",[(mode,statistics.median(wall[mode,i] for i in range(9))) for mode in [0,3]])
for name in ("fp32","fp8ref","fp8tc","fp8mlp","awq-auto","gptq-auto"):
    r=read("quality/"+name+".json")
    nll,kl,changed=zip(*r["scores"])
    assert len(nll)==504 and sum(changed)==r["summary"]["changed"]
    ppl=math.exp(statistics.mean(nll))
    if name=="fp32":base=ppl
    assert math.isclose(ppl/base,r["summary"]["ratio"]) and math.isclose(statistics.mean(kl),r["summary"]["kl"])
    print(name,round(ppl/base,5),round(statistics.mean(kl),6),sum(changed))
def report(path,warm,repeats,keys,metrics):
    rows=lines(path)
    groups=defaultdict(list)
    for x in rows:groups[tuple(x[k] for k in keys)].append(x)
    assert len(groups)==(9 if "trt" in path else 18)
    for key,values in groups.items():
        assert sorted(x["repeat"] for x in values)==list(range(-warm,repeats))
        print(key,*[round(statistics.median(x[k] for x in values if x["repeat"]>=0),3) for k in metrics])
report("latency.jsonl",2,5,["mode","length"],["ttft","tpot","ms"])
report("trt-times.jsonl",2,7,["batch","length","count"],["ms"])
trt=read("trt-compare.json")
assert len(trt)==8 and all(x["trt"]==x["fp32"] for x in trt)
print("TRT strict violations",sum(r["outside"] for r in trt))
soak=lines("soak.jsonl")
assert soak[-1]["elapsed"]>=300 and soak[-1]["restarts"]>=2 and all(x["failures"]==0 for x in soak)
assert all(x["free"]==128 for x in soak[:-1])
assert "Firefox PASS" in (d/"browser.txt").read_text()
print("Verified",soak[-1]["total"],"completed,",soak[-1]["cancelled"],"cancelled")
