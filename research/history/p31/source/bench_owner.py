"""Rank-local control, independent from HTTP service. One device at a time."""
import csv,json,torch,statistics as st
from pathlib import Path
from safetensors import safe_open
from moelab_ep import owner
root=Path('../models/olmoe')
index=json.load(open(root/'model.safetensors.index.json'))['weight_map']
def get(s):
 k='model.layers.0.mlp.'+s+'.weight'
 with safe_open(root/index[k],framework='pt',device='cpu') as f:return f.get_tensor(k)
def stack(name):
 return torch.stack([get(f'experts.{i}.{name}_proj') for i in range(64)]).cuda()
g=get('gate').cuda()
u=torch.cat([stack('gate'),stack('up')],1)
v=stack('down')
a=torch.load('../p11/raw/capture65.pt',weights_only=True,map_location='cuda')[0]['x']
assert a.shape==(65,2048) and a.dtype==torch.bfloat16
s=torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s),torch.inference_mode(),open('owner_times.csv','x') as raw,open('owner_summary.csv','x') as result:
 w=csv.writer(raw);w.writerow(['n','rank','mode','arm','round','us'])
 out=csv.writer(result);out.writerow(['n','rank','mode','before_us','after_us','ratio'])
 for n in (2,4,8,15,17,65):
  x=a[:n].contiguous()
  r=torch.nn.functional.linear(x,g)
  for rank in (0,1):
   arena=owner.Arena(True)
   def run(arm):
    owner.fused=bool(arm)
    return owner.local(x,r,u.chunk(2)[rank],v.chunk(2)[rank],rank,arena)
   ref=run(0).clone()
   assert torch.isfinite(ref).all() and torch.equal(run(1),ref)
   funcs=[];buffers=[]
   mode='graph' if n<=8 else 'eager'
   for arm in (0,1):
    for _ in range(12):run(arm)
    if mode=='graph':
     graph=torch.cuda.CUDAGraph()
     with torch.cuda.graph(graph,stream=s):y=run(arm)
     graph.replay()
     assert torch.equal(y,ref)
     buffers.append(y)
     funcs.append(graph.replay)
    else:funcs.append(lambda arm=arm:run(arm))
   times=[[],[]]
   for j in range(24):
    for arm in [j%2,1-j%2]:
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     start.record()
     for _ in range(20):funcs[arm]()
     end.record();end.synchronize()
     t=start.elapsed_time(end)*50
     times[arm].append(t)
     w.writerow([n,rank,mode,arm,j,t])
   b,c=map(st.median,times)
   out.writerow([n,rank,mode,b,c,b/c])
   print(n,rank,mode,round(b,2),round(c,2),round(b/c,3),flush=True)
s.synchronize()
