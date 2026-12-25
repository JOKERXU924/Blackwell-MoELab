"""Independent quantized reference for checks only. No inference worker calls it."""
import torch
from torch.nn.functional import linear
from safetensors.torch import load_file

def cast(x):
    # Use tensor division like CUDA div.rn. Scalar division may compile to
    # reciprocal multiplication, changing E4M3 midpoint rounding.
    peak=x.abs().amax(-1,keepdim=True)
    scale=torch.where(peak==0,1.,(peak/x.new_tensor(448.)).clamp_min(torch.finfo(torch.float32).tiny))
    return (x/scale).clamp(-448,448).to(torch.float8_e4m3fn).float(),scale

def install(model,root,mode):
    if mode in ("awq","gptq"):
        raw=load_file(root/(mode+".safetensors"),device="cuda:0")
    for name,m in model.named_modules():
        if not isinstance(m,torch.nn.Linear) or not name.endswith("_proj"):continue
        if mode=="fp8mlp" and ".mlp." not in name:continue
        if mode in ("w8a8","fp8ref","fp8tc","fp8mlp"):
            w,s=cast(m.weight)
            def forward(x,w=w,s=s):
                a,b=cast(x)
                if mode in ("fp8tc","fp8mlp"):
                    one=torch.ones(1,device=x.device)
                    y=torch._scaled_mm(a.flatten(0,1).to(torch.float8_e4m3fn),w.to(torch.float8_e4m3fn).T,
                        scale_a=one,scale_b=one,out_dtype=torch.float32,use_fast_accum=True)
                    return y.unsqueeze(0)*b*s.T
                return linear(a,w)*b*s.T
            m.forward=forward
        else:
            packed=raw[name+".codes"]
            codes=torch.stack((packed%16,packed//16),dim=-1).view(len(packed),-1,128)
            zero=raw[name+".zero"].float()
            restored=(codes.float()-zero.unsqueeze(-1))*raw[name+".scale"].unsqueeze(-1)
            m.weight.copy_(restored.flatten(1)/raw[name+".smooth"])
