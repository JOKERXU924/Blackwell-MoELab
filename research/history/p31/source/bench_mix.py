import torch,json,csv,statistics as st
import stable
from pathlib import Path
from safetensors import safe_open
root=Path('../models/olmoe')
idx=json.load(open(root/'model.safetensors.index.json'))['weight_map']
def get(name):
 k='model.layers.0.'+name+'.weight'
 with safe_open(root/idx[k],framework='pt',device='cpu') as f:return f.get_tensor(k).cuda()
assert stable.enabled and not stable.verify
w=[torch.cat([get('self_attn.'+k+'_proj') for k in 'qkv']),get('self_attn.o_proj'),get('mlp.gate')]
w=list(map(stable.prepare,w))
a=torch.load('../p11/raw/capture65.pt',weights_only=True,map_location='cuda')[0]['x']
with torch.inference_mode(),open('mix_times.csv','x') as f,open('mix_summary.csv','x') as s:
 raw=csv.writer(f);raw.writerow(['singles','long','arm','round','us'])
 out=csv.writer(s);out.writerow(['singles','long','before_us','after_us','ratio'])
 for b in range(2,8):
  for n in [8,192,512]:
   x=a.repeat(9,1)[:b+n].contiguous()
   stable.lengths.set((1,)*b+(n,))
   def calc(mode):
    stable.mixed=mode
    return [stable.linear(x,v) for v in w]
   assert all(torch.equal(u,v) for u,v in zip(calc(False),calc(True)))
   for _ in range(12):calc(False);calc(True)
   t=[[],[]]
   for j in range(24):
    for arm in [j%2,1-j%2]:
     e,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     e.record()
     for _ in range(20):calc(arm)
     z.record();z.synchronize()
     val=e.elapsed_time(z)*50
     raw.writerow([b,n,arm,j,val])
     t[arm].append(val)
   p,q=map(st.median,t)
   out.writerow([b,n,p,q,p/q])
print('18 mixed shapes matched')
