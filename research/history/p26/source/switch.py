import torch,parity,json
from pathlib import Path
from vllm.distributed.parallel_state import get_tp_group

def arm(m,mode,verify=False):
    rank=parity.install(m)
    if hasattr(m,'check_hook'):
        m.check_hook.remove()
        del m.check_hook
        m.compute_logits=m.compute_orig
    m.pool.direct=mode=='direct'
    m.pool.fast_calls=0
    for l in m.model.layers:l.self_attn.local_norm=mode!='base'
    if not verify:return rank
    m.compute_orig=m.compute_logits
    root=Path('../p21/raw')
    count=[0]
    def compare(x,path,kind,step):
        y=torch.load(path,weights_only=True,map_location='cpu')
        assert x.shape==y.shape
        x=x.cpu().double();y=y.double()
        delta=x-y
        ok=(delta.abs().amax(1)<=.5)&(delta.norm(dim=1)<=.02*y.norm(dim=1))&(torch.cosine_similarity(x,y)>=.9998)
        with open('raw/'+mode+'.jsonl','a') as f:print(json.dumps(dict(kind=kind,step=step,n=len(x),maxabs=float(delta.abs().max()),bad=int((~ok).sum()),diff=int((x.argmax(1)!=y.argmax(1)).sum()))),file=f)
    def prefill(mod,args,h):
        if len(h)>1:
            y=m.compute_orig(h)
            if rank==0:compare(y,root/'teacher_single'/f'{count[0]//16}.pt','teacher',count[0])
    m.check_hook=m.register_forward_hook(prefill)
    def capture(x,*a,**kw):
        y=m.compute_orig(x,*a,**kw)
        if rank==0:compare(y,root/'decode_single'/f'{count[0]}.pt','decode',count[0])
        count[0]+=1
        return y
    m.compute_logits=capture
    return rank
def stats(m):return m.pool.fast_calls
