import torch
import torch.nn.functional as F
FP8=torch.float8_e4m3fn

def encode(w,g,check=True):
    if w.dtype!=torch.bfloat16 or g not in (4,8,16,32,64,128):
        raise ValueError('expected BF16 and supported K group')
    if check and not torch.isfinite(w).all():raise ValueError('nonfinite weight')
    k=w.size(-1)
    x=F.pad(w.float(),(0,(-k)%g)).unflatten(-1,(-1,g))
    a=x.abs().amax(-1)
    s=torch.where(a==0,1.,(a.float() * (1.0/448.0)).clamp_min(torch.finfo(torch.float32).tiny))
    y=(x/s[...,None]).clamp(-448.,448.).to(FP8)
    return y.flatten(-2)[...,:k].contiguous(),s.contiguous()

def table(dev):
    i=torch.arange(127,device=dev)
    e=i//8
    return torch.where(e==0,i.float()*2**-9,(1+(i%8).float()/8)*torch.exp2((e-7).float()))

def decode(q,s,g):
    # Independent byte decoder. For checks only, not imported by the GEMM.
    u=q.view(torch.uint8).long()
    t=table(q.device)
    x=t[u%128]*torch.where(u>=128,-1.,1.)
    return (x*s.repeat_interleave(g,-1)[...,:q.size(-1)]).bfloat16()

def reference(w,g):
    # Nearest representable magnitude, even low bit at a midpoint.
    x=F.pad(w.double(),(0,(-w.size(-1))%g)).unflatten(-1,(-1,g))
    a=x.abs().amax(-1)
    s=torch.where(a==0,1.,(a.float() * (1.0/448.0)).clamp_min(torch.finfo(torch.float32).tiny)).float()
    m=(x.abs().float()/s[...,None]).clamp_max(448)
    t=table(w.device)
    hi=torch.searchsorted(t,m).clamp(1,126)
    lo=hi-1
    mid=(t[lo]+t[hi])/2
    u=torch.where((m>mid)|((m==mid)&(hi%2==0)),hi,lo)+128*x.signbit()
    return u.flatten(-2)[...,:w.size(-1)].byte().contiguous().view(FP8),s

if __name__=='__main__':
    torch.manual_seed(5090)
    t=table('cuda')
    assert torch.equal(t,torch.arange(127,device='cuda',dtype=torch.uint8).view(FP8).float())
    for g in [64,16]:
        for w in [torch.randn((9,131),device='cuda').bfloat16(),torch.zeros((7,67),device='cuda').bfloat16(),
                  torch.tensor([448.,0.,-0.,1.0625,1.1875,2**-10,3*2**-10,-448.],device='cuda').bfloat16()[None]]:
            q,s=encode(w,g)
            u,z=reference(w,g)
            print(w.shape,(q.view(torch.uint8)!=u.view(torch.uint8)).sum().item(),(s-z).abs().max().item())
            assert torch.equal(q.view(torch.uint8),u.view(torch.uint8)) and torch.equal(s,z)
            y=decode(q,s,g)
            assert torch.equal(y,(q.float()*s.repeat_interleave(g,-1)[...,:w.size(-1)]).bfloat16())
        print(g,q.view(torch.uint8).tolist())
    for bad in [torch.nan,torch.inf,-torch.inf]:
        try:encode(torch.tensor([[bad]],dtype=torch.bfloat16),64)
        except ValueError:continue
        raise AssertionError()
    print('PASS E4M3FN codes, tails, signed zero, RNE ties and rejection')
