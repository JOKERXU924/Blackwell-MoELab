"""Run real TensorRT-LLM generation with protocol checks."""
from pathlib import Path
import sys,subprocess,json
job=dict(op="submit",id="t",tokens=[17,15,14499,404,253],max_tokens=4,ignore_eos=True)
proc=subprocess.run(["bash","runtime/trt.sh",str(Path(sys.argv[1]).resolve()),"tensorrt","2"],
    input="".join(json.dumps(j)+"\n" for j in [job,dict(op="tick")]),
    text=True,stdout=subprocess.PIPE,check=True,timeout=360)
ready,submitted,result=map(json.loads,proc.stdout.splitlines())
assert ready["mode"]=="tensorrt"
event,=result["events"]
assert event["id"]==submitted["id"]=="t" and event["generation"]==submitted["generation"]
assert event["finish"]=="length" and len(event["tokens"])==4
print(proc.stdout,end="")
if event["tokens"]!=[60,284,220,16]:raise SystemExit("different greedy tokens from FP32")
