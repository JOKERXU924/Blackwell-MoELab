from engine import *
import quant,w8,moelab_grouped.kernels as orig
def convert(w,g):
    q=torch.empty_like(w,dtype=quant.FP8)
    s=torch.empty((*w.shape[:2],w.size(2)//g),device=w.device,dtype=torch.float32)
    restored=torch.empty_like(w)
    for i in range(0,64,4):
        a,b=quant.encode(w[i:i+4],g)
        q[i:i+4].copy_(a)
        s[i:i+4].copy_(b)
        restored[i:i+4].copy_(quant.decode(a,b,g))
    return (q,s,g),restored
@torch.inference_mode()
def test(i,m,x,g):
    r=m.gate(x)[0]
    e=m.experts
    a,c=convert(e.w13_weight,g)
    b,d=convert(e.w2_weight,g)
    for n in (1,65):
        args=x[:n],r[:n]
        y,p,parts=w8.execute(*args,a,b,8,True)
        z,ref,stages=orig.execute(*args,c,d,8,True)
        full=orig.execute(*args,e.w13_weight,e.w2_weight,8)
        delta=(y.float()-full.float())
        errors={k:(v.float()-stages[k].float()).abs().max().item() for k,v in parts.items()}
        row=dict(layer=i,group=g,n=n,counts=p.counts.tolist(),kernel_max=errors,
                 rel_l2=(delta.norm()/full.float().norm()).item(),max_abs=delta.abs().max().item())
        print(json.dumps(row),file=log,flush=True)
        assert torch.isfinite(y).all() and all(v==0 for v in errors.values()) and torch.equal(p.expert_id,ref.expert_id)
llm,runner=start()
try:
    inputs={}
    def collect(m,args):
        if m.i not in inputs:inputs[m.i]=args[0].detach().clone().reshape(-1,2048)
    layers=runner.model.model.layers
    handles=[l.mlp.register_forward_pre_hook(collect) for l in layers]
    generate(llm,json.load(open('../olmoe.json'))[0][:65],1)
    for h in handles:h.remove()
    assert len(inputs)==16
    with (R/'layers.jsonl').open('w') as log:
        for g in (64,16):
            for i,l in enumerate(layers):test(i,l.mlp,inputs[i],g)
    print('PASS')
finally:close(llm)
