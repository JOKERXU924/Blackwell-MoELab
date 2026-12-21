import torch,csv,json
from pathlib import Path
a,b=[Path('raw/decode_'+m) for m in ('single','fullqkv')]
with open('decode.csv','w') as f:
 w=csv.writer(f);w.writerow(['step','absmax','rel','cos','same_id','gap','pass'])
 errors=0
 u,v=[sum(json.loads((d/'ids.json').read_text()),[]) for d in (a,b)]
 assert len(u)==len(v)==256
 for i,(j,k) in enumerate(zip(u,v)):
  x,y=[torch.load(d/f'{i}.pt',map_location='cpu',weights_only=True).double()[0] for d in (a,b)]
  assert x.argmax()==j and y.argmax()==k
  mx=float((x-y).abs().max());rel=float((x-y).norm()/x.norm());cos=float(torch.cosine_similarity(x,y,0))
  ok=mx<=.5 and rel<=.02 and cos>=.9998 and j==k
  errors+=int(not ok)
  w.writerow([i,mx,rel,cos,j==k,float(-x.topk(2).values.diff()[0]),ok])
print('decode bad',errors)
assert not errors
