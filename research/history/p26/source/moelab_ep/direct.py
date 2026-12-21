"""One real token, eight expert slots. Only the owner produces a nonzero branch."""
import torch,triton
import triton.language as tl

@triton.jit
def project(X,W,Ids,Y,Rank:tl.constexpr,Down:tl.constexpr):
    pid=tl.program_id(0)
    slot=pid//32
    e=tl.load(Ids+slot)-32*Rank
    cols=pid%32*64+tl.arange(0,64)
    out=Y+slot*2048+cols
    if (e<0)|(e>=32):
        tl.store(out,tl.full([64],0.,tl.float32))
        return
    K:tl.constexpr=1024 if Down else 2048
    r=tl.arange(0,16)
    acc=tl.zeros((16,64),tl.float32)
    for b in range(K//64):
        k=b*64+tl.arange(0,64)
        a=tl.load(X+(slot if Down else 0)*K+k)
        w=tl.load(W+e.to(tl.int64)*2048*K+cols[None,:]*K+k[:,None])
        acc+=tl.dot(tl.broadcast_to(a[None,:],(16,64)),w)
    tl.store(out,tl.sum(tl.where(r[:,None]==0,acc,0.),0))

def direct(x,weights,ids,w13,w2,rank,arena):
    with arena.lease(x,8) as (_,gu,act,down):
        project[(256,)](x,w13,ids,gu,rank,False,num_warps=4)
        torch.ops._C.silu_and_mul(act,gu)
        project[(256,)](act,w2,ids,down,rank,True,num_warps=4)
        return (down*weights.reshape(8,1)).bfloat16().view(1,8,2048)
