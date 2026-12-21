import os,torch
from pathlib import Path
from vllm.distributed.parallel_state import get_tp_group
def install(m):
    rank=get_tp_group().rank_in_group
    name=os.environ['TEACH_MODE']
    if name=='fullqkv':
        import parity
        parity.install(m)
        parity.install(m)
    elif name!='single':
        raise ValueError(name)
    orig=m.compute_logits
    seq=0
    def record(x,*args,**kw):
        nonlocal seq
        y=orig(x,*args,**kw)
        if rank==0:
            assert y.shape==(1,50304) and torch.isfinite(y).all()
            torch.save(y.cpu(),Path('raw')/('decode_'+name)/f'{seq}.pt')
        seq+=1
        return y
    m.compute_logits=record
    return rank
