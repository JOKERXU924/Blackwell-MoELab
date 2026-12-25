"""Steady single-request engine wall times. No telemetry sampling or profiler."""
import os,json,time,sys,tempfile,subprocess
from pathlib import Path
from check import launch
q,w4,out=map(lambda p:Path(p).resolve(),sys.argv[1:4])
ids=json.loads((out/"tokens.json").read_text())["ids"]
gpu=os.environ["CUDA_VISIBLE_DEVICES"]
assert gpu.isdigit()
def snapshot():
    return subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip()
with tempfile.TemporaryDirectory() as tmp,(out/"latency.jsonl").open("w") as f:
    for name in ["fp32","fp8tc","fp8mlp","awq-off","awq-force","awq-auto","gptq-off","gptq-force","gptq-auto"]:
        mode,_,policy=name.partition("-")
        os.environ["MOELAB_W4"]=policy or "auto"
        os.environ.pop("MOELAB_W4_UNPACK",None)
        proc,ask=launch(Path("consistent/dynamic").resolve(),w4 if policy else q,mode,[64,16,32,4,16],Path(tmp))
        try:
            for length,cap in [(16,16),(128,8)]:
                env=snapshot()
                rows=[]
                for repeat in range(-2,5):
                    t0=time.perf_counter_ns()
                    r=ask("submit",id="x",tokens=ids[:length],max_tokens=cap,ignore_eos=True)
                    assert "generation" in r
                    tokens=[]
                    while len(tokens)<cap:
                        r=ask("tick")
                        e,=r["events"]
                        if e.get("tokens"):
                            if not tokens:ttft=(time.perf_counter_ns()-t0)/1e6
                            tokens.extend(e["tokens"])
                    ms=(time.perf_counter_ns()-t0)/1e6
                    assert len(tokens)==cap and r["state"]["free"]==64
                    rows.append(dict(mode=name,length=length,count=cap,repeat=repeat,ttft=ttft,tpot=(ms-ttft)/(cap-1),ms=ms,tokens=tokens))
                finish=snapshot()
                for row in rows:f.write(json.dumps(dict(row,before=env,after=finish))+"\n")
                f.flush()
                print(name,length,len(rows),flush=True)
        finally:
            proc.stdin.close()
            assert proc.wait()==0
