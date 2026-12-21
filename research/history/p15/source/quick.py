from quant import *
import w8,moelab_grouped.kernels as b
torch.manual_seed(5090)
for k in (71,):
 for g in (64,):
  x=torch.randn(33,k,device='cuda').bfloat16()
  r=torch.randn(33,5,device='cuda').bfloat16()
  w=torch.randn(5,130,k,device='cuda').bfloat16()
  p=w8.route(r,1)
  q,s=encode(w,g)
  a=w8.grouped(x,(q,s,g),p,64)
  ref=b.grouped(x,decode(q,s,g),p,64)
  print(k,g,(a-ref).abs().max().item(),flush=True)
  print((a!=ref).sum().item(),(a.bfloat16()!=ref.bfloat16()).sum().item())
