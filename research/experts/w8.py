import torch
import triton
import triton.language as tl
from dataclasses import dataclass

@triton.jit
def _branch_gemm(X,W,S,G:tl.constexpr,Offsets,TileEnds,Y,M,N:tl.constexpr,K:tl.constexpr,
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
        # One 16-bit access per two adjacent E4M3FN codes; pad K to an even pitch.
        pair=k//2
        pitch=tl.cdiv(K,2)
        packed=tl.load(W+(expert.to(tl.int64)*N+cols[:,None])*pitch+pair[None,:],
                       (cols[:,None]<N)&(pair[None,:]<pitch),0)
        vals=tl.inline_asm_elementwise("cvt.rn.f16x2.e4m3x2 $0, $1;",constraints="=r,h",
            dtype=tl.uint32,is_pure=True,pack=1,args=[packed])
        lo=(vals&65535).to(tl.uint16).to(tl.float16,bitcast=True)
        hi=(vals>>16).to(tl.uint16).to(tl.float16,bitcast=True)
        w=tl.trans(tl.where(k[None,:]%2==0,lo,hi))
        # Same expert and output column. Groups run along K, not across rows.
        gs=tl.cdiv(K,G)
        scale=tl.load(S+(expert.to(tl.int64)*N+cols[None,:])*gs+k[:,None]//G,
                      (k[:,None]<K)&(cols[None,:]<N),0.)
        wb=(w.to(tl.float32)*scale).to(tl.bfloat16)
        acc+=tl.dot(a,wb)
    tl.store(Y+rows[:,None]*N+cols[None,:],acc,(rows[:,None]<last)&(cols[None,:]<N))

from moelab_grouped.kernels import route

def grouped(x,w,p,bk):
    w,s,g=w
    e,n,k=w.shape
    assert s.shape==(e,n,triton.cdiv(k,g)) and s.dtype==torch.float32 and s.is_contiguous() and w.is_contiguous() and s.device==w.device
    m=x.shape[0]
    assert x.shape==(m,k) and e==len(p.counts) and x.device==w.device==p.counts.device
    assert x.dtype==torch.bfloat16 and w.dtype==torch.float8_e4m3fn and x.is_cuda
    if max(m*k,m*n)>=2**31:raise ValueError('activation too large')
    out=torch.empty((m,n),device=x.device,dtype=torch.float32)
    if m:
        bound=min(m,triton.cdiv(m,16)+e-1)
        if k%2:w=torch.nn.functional.pad(w.view(torch.uint8),(0,1))
        _branch_gemm[(bound*triton.cdiv(n,64),)](x.contiguous(),w.view(torch.uint16),s,g,p.offsets,
            p.tile_ends,out,m,n,k,e,triton.next_power_of_2(e),16,64,bk,num_warps=4)
    return out

def execute(x,router,w13,w2,k,debug=False):
    t,d=x.shape
    e,h2,d2=w13[0].shape
    assert router.shape==(t,e) and d==d2 and h2%2==0 and w2[0].shape==(e,d,h2//2)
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
