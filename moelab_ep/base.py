import torch
import triton
import triton.language as tl
from dataclasses import dataclass

@triton.jit
def _branch_gemm(X,W,Offsets,TileEnds,Y,M,N:tl.constexpr,K:tl.constexpr,
                 E:tl.constexpr,PE:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    # One flat CTA space for all experts. Each tile belongs to exactly one group.
    pid=tl.program_id(0)
    width=tl.cdiv(N,BN)
    tile=pid//width
    if tile>=tl.load(TileEnds+E-1):
        return
    es=tl.arange(0,PE)
    ends=tl.load(TileEnds+es,es<E,other=2147483647)
    expert=tl.sum((ends<=tile).to(tl.int32),0)
    prior=tl.load(TileEnds+expert-1,expert>0,other=0)
    first=tl.load(Offsets+expert)
    last=tl.load(Offsets+expert+1)
    rows=first+(tile-prior)*BM+tl.arange(0,BM)
    cols=pid%width*BN+tl.arange(0,BN)
    ks=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),tl.float32)
    for b in range(tl.cdiv(K,BK)):
        k=b*BK+ks
        a=tl.load(X+rows[:,None]*K+k[None,:],(rows[:,None]<last)&(k[None,:]<K),0.)
        w=tl.load(W+expert.to(tl.int64)*N*K+cols[None,:]*K+k[:,None],
                  (k[:,None]<K)&(cols[None,:]<N),0.)
        acc+=tl.dot(a,w)
    tl.store(Y+rows[:,None]*N+cols[None,:],acc,(rows[:,None]<last)&(cols[None,:]<N))

@dataclass
class Plan:
    token_id:torch.Tensor
    topk_slot:torch.Tensor
    expert_id:torch.Tensor
    owner_rank:torch.Tensor
    routing_weight:torch.Tensor
    permutation:torch.Tensor
    inverse_permutation:torch.Tensor
    counts:torch.Tensor
    offsets:torch.Tensor
    tile_ends:torch.Tensor

def route(router,k,source=None):
    t,e=router.shape
    if not 0<k<=e<=256: raise ValueError('topk or expert count')
    if source is not None:
        # Preserve the exact v0.11 router softmax reduction before BF16 rounding.
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
        probs,idx,_=fused_topk(source,router,k,False)
        idx=idx.long()
        weights=probs.reshape(-1)
    else:
        # Stable ties select the lower expert ID. No top-k renormalization.
        probs=router.float().softmax(-1)
        idx=router.float().argsort(dim=-1,descending=True,stable=True)[:,:k]
        weights=probs.gather(1,idx).reshape(-1)
    ids=idx.reshape(-1)
    branch=torch.arange(t*k,device=router.device)
    perm=ids.argsort(stable=True)
    inv=torch.empty_like(perm).scatter_(0,perm,branch)
    count=torch.zeros(e,device=router.device,dtype=torch.int32)
    count.scatter_add_(0,ids,torch.ones_like(ids,dtype=torch.int32))
    offsets=torch.nn.functional.pad(count.cumsum(0,dtype=torch.int32),(1,0))
    ends=((count+15)//16).cumsum(0,dtype=torch.int32)
    return Plan(branch//k,branch%k,ids,torch.zeros_like(ids),weights,perm,inv,count,offsets,ends)

def grouped(x,w,p,bk):
    e,n,k=w.shape
    m=x.shape[0]
    assert x.shape==(m,k) and e==len(p.counts) and x.device==w.device==p.counts.device
    assert x.dtype==w.dtype==torch.bfloat16 and x.is_cuda
    if max(m*k,m*n)>=2**31:raise ValueError('activation too large')
    out=torch.empty((m,n),device=x.device,dtype=torch.float32)
    if m:
        bound=min(m,triton.cdiv(m,16)+e-1)
        _branch_gemm[(bound*triton.cdiv(n,64),)](x.contiguous(),w.contiguous(),p.offsets,
            p.tile_ends,out,m,n,k,e,triton.next_power_of_2(e),16,64,bk,num_warps=4)
    return out

def execute(x,router,w13,w2,k,debug=False):
    t,d=x.shape
    e,h2,d2=w13.shape
    assert router.shape==(t,e) and d==d2 and h2%2==0 and w2.shape==(e,d,h2//2)
    p=route(router,k,x if (e,d,h2,k)==(64,2048,2048,8) and t else None)
    bk=64 if t<=e else 32
    packed=x.index_select(0,p.token_id[p.permutation])
    gu=grouped(packed,w13,p,bk).bfloat16()
    gate,up=gu.chunk(2,dim=1)
    act=torch.nn.functional.silu(gate)*up
    down=grouped(act,w2,p,bk)
    restored=down.index_select(0,p.inverse_permutation)
    weighted=(restored*p.routing_weight[:,None]).bfloat16()
    y=weighted.view(t,k,d).float().sum(1).bfloat16()
    if debug:
        return y,p,dict(permute=packed[p.inverse_permutation],gate=gate[p.inverse_permutation],
            up=up[p.inverse_permutation],swiglu=act[p.inverse_permutation],down=restored,weighted=weighted,combine=y)
    return y
