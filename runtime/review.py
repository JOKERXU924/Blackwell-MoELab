"""Offline verification of the recorded development runs. No GPU required."""
import csv,json,math
from pathlib import Path

root=Path(__file__).resolve().parent/"results"
def read(name):
    return json.loads((root/(name+".json")).read_text())

def main():
    for name in ["Q","O","awq.same","gptq.same","w8a8.same","awq.fp32","gptq.fp32","w8a8.fp32"]:
        j=read(name)
        s=j["state"]
        assert s["active"]==s["reserved"]==s["waiting"]==0 and s["free"]==s["pages"]
        assert len(j["rows"])==15
        outside={k:sum(r[k][1] for r in j["rows"]) for k in ("kv","logits")}
        outside["top1"]=sum(r["top1"] for r in j["rows"])
        assert outside==j["outside"]
        assert any(outside.values())==(name not in ("Q","O","gptq.same"))
        print(name,outside)
    for name in ("projections","initial-scalar-reference"):
        p=read(name)
        assert len(p)==392 and len({r["projection"] for r in p})==196
        print(name,sum(r["outside"] for r in p))
        assert all(math.isfinite(r["peak"]) for r in p)
        assert sum(r["outside"] for r in p)==(0 if name=="projections" else 67502)
    with (root/"limited.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==19779 and not any(int(r["outside_fp32"]) or r["top1_ref"]!=r["top1_test"] for r in rows)
    assert "custom launches 53" in (root/"gate.txt").read_text()
    assert "0 bytes leaked" in (root/"memcheck.txt").read_text()
    assert "ERROR SUMMARY: 0 errors" in (root/"memcheck.txt").read_text()
    assert "QMMA.16832.F32.E4M3.E4M3" in (root/"instructions.txt").read_text()
    ready,submitted,result=map(json.loads,(root/"tensorrt.jsonl").read_text().splitlines())
    assert ready["mode"]=="tensorrt" and result["events"][0]["tokens"]==[60,284,220,16]
    ranks=[json.loads(line) for line in (root/"verification.txt").read_text().splitlines() if line.startswith('{"rank"')]
    assert sorted(r["rank"] for r in ranks)==[0,1] and ranks[0]["tokens"]==ranks[1]["tokens"]
    assert all(r["recomputed_prompt"]==0 and r["bytes"]==2064384 for r in ranks)
    print("Evidence consistent. Rejected modes remain rejected.")
if __name__=="__main__":
    main()
