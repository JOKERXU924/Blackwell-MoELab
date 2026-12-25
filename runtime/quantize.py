"""Offline activation calibration. Emits project-native group-128 W4 packs."""
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import save_file

G=128
def affine(w):
    lo=w.amin(-1).clamp_max(0)
    hi=w.amax(-1).clamp_min(0)
    s=((hi-lo)/15).clamp_min(1e-8)
    z=(-lo/s).round().clamp(0,15)
    q=(w/s[...,None]+z[...,None]).round().clamp(0,15)
    return q,s,z

def awq(w,x):
    """Choose a channel smoothing exponent by actual layer-output reconstruction."""
    n,k=w.shape
    target=x@w.T
    best=None
    for alpha in [0,.25,.5,.75,1]:
        smooth=x.abs().mean(0).clamp_min(1e-5).pow(alpha)
        smooth/=(smooth.min()*smooth.max()).sqrt()
        q,s,z=affine((w*smooth).view(n,-1,G))
        restored=((q-z[...,None])*s[...,None]).reshape(n,k)/smooth
        mse=(x@restored.T-target).square().mean().item()
        if best is None or mse<best[0]:
            best=(mse,q,s,z,smooth)
    return best[1:]

def gptq(w,x):
    """Block-diagonal activation Hessian with intra-group sequential error feedback."""
    n,k=w.shape
    xg=x.view(-1,k//G,G).transpose(0,1)
    h=xg.transpose(1,2)@xg/x.shape[0]
    h.diagonal(dim1=1,dim2=2).add_(.01*h.diagonal(dim1=1,dim2=2).mean(1,keepdim=True)+1e-6)
    u=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True)
    v=w.view(n,-1,G).clone()
    q,s,z=affine(v)
    for i in range(G):
        qi=(v[:,:,i]/s+z).round().clamp(0,15)
        q[:,:,i]=qi
        if i+1<G:
            err=(v[:,:,i]-(qi-z)*s)/u[:,i,i]
            v[:,:,i+1:]-=err[...,None]*u[:,i,i+1:]
    return q,s,z,w.new_ones(k)

def pack(w,x,method):
    assert w.shape[1]%G==0 and torch.isfinite(x).all() and torch.isfinite(w).all()
    q,s,z,sm=method(w,x)
    raw=q.reshape_as(w).byte()
    codes=raw[:,::2] | (raw[:,1::2]<<4)
    assert torch.equal(torch.stack((codes&15,codes>>4),-1).flatten(1),raw)
    return {"codes":codes,"scale":s,"zero":z.byte(),"smooth":sm}

if __name__=="__main__":
    from transformers import AutoModelForCausalLM
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(str(args.model),dtype=torch.float32,local_files_only=True,
          attn_implementation="eager").cuda().eval()
    assert model.config.model_type=="qwen3" and model.config.hidden_size==1024
    for f in ("config.json","model.safetensors","tokenizer.json"):
        (args.output/f).symlink_to((args.model/f).resolve())
    act={}
    def hook(name):
        def capture(mod,args):
            act[name]=args[0].reshape(-1,mod.in_features).detach()
        return capture
    layers={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.endswith("_proj")}
    assert len(layers)==196
    handles=[m.register_forward_pre_hook(hook(n)) for n,m in layers.items()]
    ids=torch.randint(0,32000,(4,64),generator=torch.Generator().manual_seed(5090))
    model.model(input_ids=ids.cuda(),use_cache=False)
    for h in handles:h.remove()
    for method in [awq,gptq]:
        fields={}
        for name,layer in layers.items():
            for field,t in pack(layer.weight,act[name],method).items():
                fields[name+"."+field]=t.contiguous().cpu()
        save_file(fields,args.output/(method.__name__+".safetensors"))
        print(method.__name__,len(layers),sum(t.numel()*t.element_size() for t in fields.values()),flush=True)
