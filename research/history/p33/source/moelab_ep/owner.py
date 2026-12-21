import os
from .indexed import indexed
fused=os.getenv("P31") in ("expert","fusion")
import torch,threading,triton
from contextlib import contextmanager
from .base import _branch_gemm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

class Arena:
    """One cache per worker, stream and size class. No concurrent leases."""
    def __init__(self,reuse):
        self.reuse=reuse
        self.cache={}
        self.lock=threading.Lock()
        self.allocations=0
    @contextmanager
    def lease(self,x,n):
        stream=torch.cuda.current_stream(x.device)
        key=(x.device,stream.cuda_stream,1 if n<=512 else 2)
        if not self.lock.acquire(blocking=False):raise RuntimeError('overlapping workspace lease')
        try:
            if not self.reuse or key not in self.cache or self.cache[key][0].shape[0]<n:
                self.allocations+=1
                buf=tuple(torch.empty((n,w),device=x.device,dtype=d) for w,d in
                    [(2048,torch.bfloat16),(2048,torch.bfloat16),(1024,torch.bfloat16),(2048,torch.float32)])
                if self.reuse:self.cache[key]=buf
            else:buf=self.cache[key]
            yield tuple(b[:n] for b in buf)
        finally:self.lock.release()

def local(x,r,w13,w2,rank,arena,debug=False):
    t,d=x.shape
    assert d==2048 and r.shape==(t,64) and t<=4096 and rank in (0,1)
    assert w13.shape==(32,2048,2048) and w2.shape==(32,2048,1024)
    assert x.dtype==w13.dtype==w2.dtype==torch.bfloat16 and w13.is_contiguous() and w2.is_contiguous()
    if not t:
        return x.clone() if not debug else (x.clone(),torch.zeros(32,device=x.device,dtype=torch.int32))
    weights,experts,_=fused_topk(x,r.contiguous(),8,False)
    if t==1 and not debug and getattr(arena,'direct',False):
        from .direct import direct
        arena.fast_calls+=1
        if arena.fast_calls==1:print("P26 direct",rank,flush=True)
        return direct(x,weights,experts,w13,w2,rank,arena)
    ids=experts.flatten()
    # Remote branches sort into sentinel bucket 32, never receive a GEMM tile.
    keys=torch.where(ids//32==rank,ids%32,32)
    counts=torch.zeros(33,dtype=torch.int32,device=x.device)
    counts.scatter_add_(0,keys.long(),torch.ones_like(keys))
    counts=counts[:32]
    offsets=torch.nn.functional.pad(counts.cumsum(0,dtype=torch.int32),(1,0))
    ends=((counts+15)//16).cumsum(0,dtype=torch.int32)
    perm=keys.argsort(stable=True)
    if fused and not debug:
        if not getattr(arena,'seen_index',False):
            print('P31 fused',rank,t,flush=True)
            arena.seen_index=True
        return indexed(x,perm,weights,w13,w2,offsets,ends)
    inv=torch.empty_like(perm).scatter_(0,perm,torch.arange(t*8,device=x.device))
    n=t*8
    def gemm(a,w,out):
        bound=min(n,triton.cdiv(n,16)+31)
        _branch_gemm[(bound*32,)](a,w,offsets,ends,out,n,2048,w.shape[2],32,32,16,64,64 if t<=64 else 32,num_warps=4)
    with arena.lease(x,n) as (packed,gu,act,down):
        torch.index_select(x,0,perm//8,out=packed)
        gu.zero_()
        gemm(packed,w13,gu)
        torch.ops._C.silu_and_mul(act,gu)
        down.zero_()
        gemm(act,w2,down)
        # Weight after Down. Zeros for off-rank branches, inverse maps each branch once.
        branches=(down.index_select(0,inv)*weights.reshape(-1,1)).bfloat16()
        y=branches.view(t,8,d)
    return (y,counts) if debug else y
