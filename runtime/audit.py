"""Isolate each FP8 projection using the exact activation its caller supplied."""
import os,sys,json,tempfile,subprocess
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from formats import cast

torch.backends.cuda.matmul.allow_tf32=False
root=Path(sys.argv[1]).resolve()
job=dict(op="submit",id="probe",tokens=[17,15,14499,404,253],max_tokens=2,ignore_eos=True)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"trace"
    result=subprocess.run(["build/dynamic",str(root),"w8a8","32","4","16","3","8"],
        env=dict(os.environ,MOELAB_AUDIT=str(path)),text=True,check=True,capture_output=True,
        input="\n".join(map(json.dumps,[job,dict(op="tick"),dict(op="tick")]))+"\n")
    assert json.loads(result.stdout.splitlines()[-1])["state"]["fp8_calls"]==392
    records=[]
    with path.open("rb") as f,safe_open(root/"model.safetensors",framework="pt",device=0) as weights:
        while header:=f.readline():
            name,m,k,n=header.decode().split()
            m,k,n=map(int,(m,k,n))
            def read(width):
                return torch.from_numpy(np.fromfile(f,dtype="<f4",count=m*width).reshape(m,width)).cuda()
            x,y=read(k),read(n)
            w,s=cast(weights.get_tensor(name+".weight").float())
            a,b=cast(x)
            z=torch.nn.functional.linear(a,w)*b*s.T
            diff=(z-y).abs()
            assert torch.isfinite(diff).all()
            records.append(dict(projection=name,m=m,k=k,n=n,peak=diff.max().item(),
                outside=(diff>3e-4+1e-4*z.abs()).sum().item()))
    assert len(records)==392 and len(set(r["projection"] for r in records))==196
    Path(sys.argv[2]).write_text(json.dumps(records,indent=1))
    count=sum(r["outside"] for r in records)
    print("projections",len(records),"outside",count,"peak",max(r["peak"] for r in records))
    if count:raise SystemExit(4)
