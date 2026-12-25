"""First E4M3 input-code drift versus a free-running, same-format torch forward."""
import tempfile,subprocess,json,os,sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from formats import cast,install

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False
root=Path(sys.argv[1]).resolve()
ids=[17,15,14499,404,253]
native={}
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"native"
    commands=[dict(op="submit",id="x",tokens=ids,max_tokens=1),dict(op="tick")]
    subprocess.run(["build/dynamic",str(root),"w8a8","32","4","16","3","8"],
        env=dict(os.environ,MOELAB_AUDIT=str(path)),text=True,check=True,capture_output=True,
        input="".join(json.dumps(x)+"\n" for x in commands))
    with path.open("rb") as f:
        while header:=f.readline():
            name,m,k,n=header.decode().split()
            native[name]=torch.from_numpy(np.fromfile(f,dtype="<f4",count=int(m)*int(k))).cuda()
            f.seek(int(m)*int(n)*4,1)
    assert len(native)==196
model=AutoModelForCausalLM.from_pretrained(root,dtype=torch.float32,attn_implementation="eager",
    local_files_only=True).cuda().eval()
install(model,root,"w8a8")
report=[]
def compare(name):
    def hook(module,args):
        x=args[0].flatten(0,1)
        original=native[name].view_as(x)
        a,s=cast(original)
        b,t=cast(x)
        report.append(dict(name=name,peak=(x-original).abs().max().item(),
            code_mismatch=(a!=b).sum().item(),scale_peak=(s-t).abs().max().item()))
    return hook
for name,module in model.named_modules():
    if name in native:module.register_forward_pre_hook(compare(name))
model(torch.tensor([ids],device="cuda"),use_cache=True)
assert len(report)==196
Path(sys.argv[2]).write_text(json.dumps(report,indent=1))
print("First different activation codes",next((r for r in report if r["code_mismatch"]),None))
