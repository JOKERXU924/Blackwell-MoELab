"""Stable owner sort retained. Gather X on GateUp load, scatter Down into branch slots."""
import torch,triton
import triton.language as tl

@triton.jit
def project(X,W,Offsets,TileEnds,Perm,Weights,Y,BK:tl.constexpr,Down:tl.constexpr):
    pid=tl.program_id(0)
    tile=pid//32
    if tile>=tl.load(TileEnds+31):
        return
    es=tl.arange(0,32)
    ends=tl.load(TileEnds+es)
    expert=tl.sum((ends<=tile).to(tl.int32),0)
    prior=tl.load(TileEnds+expert-1,expert>0,other=0)
    first=tl.load(Offsets+expert)
    last=tl.load(Offsets+expert+1)
    rows=first+(tile-prior)*16+tl.arange(0,16)
    valid=rows<last
    slot=tl.load(Perm+rows,valid,0).to(tl.int32)
    cols=pid%32*64+tl.arange(0,64)
    K:tl.constexpr=1024 if Down else 2048
    src=rows if Down else slot//8
    dest=slot if Down else rows
    acc=tl.zeros((16,64),tl.float32)
    for b in range(K//BK):
        k=b*BK+tl.arange(0,BK)
        a=tl.load(X+src[:,None]*K+k[None,:],valid[:,None],0.)
        w=tl.load(W+expert.to(tl.int64)*2048*K+cols[None,:]*K+k[:,None])
        acc+=tl.dot(a,w)
    if Down:
        scale=tl.load(Weights+slot,valid,0.).to(tl.float32)
        acc=acc*scale[:,None]
    tl.store(Y+dest[:,None]*2048+cols[None,:],acc,valid[:,None])

def indexed(x,perm,weights,w13,w2,offsets,ends):
    t=len(x)
    n=t*8
    assert weights.is_contiguous() and weights.dtype==torch.float32
    assert x.is_contiguous() and x.dtype==torch.bfloat16
    # Scratch has current-stream lifetime (captured pool for graph calls).
    gu=x.new_zeros((n,2048))
    act=x.new_empty((n,1024))
    branches=x.new_zeros((n,2048))
    grid=(min(n,triton.cdiv(n,16)+31)*32,)
    bk=64 if t<=64 else 32
    project[grid](x,w13,offsets,ends,perm,weights,gu,bk,False,num_warps=4)
    torch.ops._C.silu_and_mul(act,gu)
    project[grid](act,w2,offsets,ends,perm,weights,branches,bk,True,num_warps=4)
    return branches.view(t,8,2048)
