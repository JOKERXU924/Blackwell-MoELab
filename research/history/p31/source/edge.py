import torch,csv
from moelab_ep import owner
torch.manual_seed(5090)
torch.set_default_device('cuda')
dt=torch.bfloat16
w13=torch.randn((32,2048,2048),dtype=dt)*.02
w2=torch.randn((32,2048,1024),dtype=dt)*.02
arena=owner.Arena(True)
with open('edges.csv','w') as f:
 w=csv.writer(f);w.writerow(['t','pattern','owner','absmax','nonzero'])
 for n in (2,3,7,8,15,16,17,63,64,65,193,513,1024):
  x=torch.randn((n,2048),dtype=dt)
  for pattern in ('balanced','skew','cross'):
   r=torch.randn((n,64),dtype=dt)
   if pattern=='skew':r[:,:8]+=20
   if pattern=='cross':
    r[:,:4]+=20;r[:,32:36]+=20
   for rank in (0,1):
    def calc(fused):
     owner.fused=fused
     return owner.local(x,r,w13,w2,rank,arena)
    a=calc(False);b=calc(True)
    assert torch.equal(a,b) and torch.isfinite(b).all(),(n,pattern,rank,(a-b).abs().max())
    nz=int(b.count_nonzero())
    if pattern=='skew' and rank==1:assert nz==0
    w.writerow([n,pattern,rank,float((a-b).abs().max()),nz])
print('PASS 78 owner cases')
