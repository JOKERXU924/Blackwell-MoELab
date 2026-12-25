"""Compare full TRT generation logits to FP32 under the TRT output trajectory."""
from pathlib import Path
from check import launch
import numpy as np
import tempfile,sys,json
out=Path(sys.argv[2])
trace=json.loads((out/"trt-trace.json").read_text())
z=np.fromfile(out/"generation.f32","<f4").reshape(8,151936)
assert z.argmax(-1).tolist()==trace["tokens"]
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    p,ask=launch(Path("build/dynamic").resolve(),Path(sys.argv[1]).resolve(),"fp32",[32,16,64,1,64],folder)
    prompt=trace["ids"]+trace["tokens"][:-1]
    ask("submit",id="check",tokens=prompt,max_tokens=1,ignore_eos=True)
    step=ask("tick",trace=True)
    assert step["rows"]==len(prompt)
    y=np.fromfile(folder/"logits.f32","<f4").reshape(-1,151936)[-8:]
    p.stdin.close()
    assert p.wait()==0
def logp(x):
    x=x.astype(np.float64)
    x-=x.max(axis=-1,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=-1,keepdims=True))
a,b=logp(y),logp(z)
assert np.isfinite(a).all() and np.isfinite(b).all()
rows=[]
for i,(u,v) in enumerate(zip(y,z)):
    gap=np.sort(u)[-2:]
    rows.append(dict(position=i,fp32=int(u.argmax()),trt=int(v.argmax()),gap=float(gap[1]-gap[0]),
        max_abs=float(abs(u-v).max()),outside=int((abs(u-v)>2e-4+5e-5*abs(u)).sum()),
        kl=float(np.exp(a[i])@(a[i]-b[i]))))
(out/"trt-compare.json").write_text(json.dumps(rows,indent=2))
print("outside",sum(r["outside"] for r in rows),"top1",sum(r["fp32"]!=r["trt"] for r in rows))
