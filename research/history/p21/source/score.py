import torch,json,sys,csv,hashlib
from pathlib import Path
torch.set_num_threads(4)
def load(m,f):return torch.load(Path('raw')/('teacher_'+m)/f,map_location='cpu',weights_only=True)
for mode in sys.argv[1:]:
 rows=[]
 for i,ids in enumerate(json.load(open('evidence/p15/inputs.json'))):
  for name in ('single',mode):
   root=Path('raw')/('teacher_'+name)
   r=json.loads((root/'rows.jsonl').read_text().splitlines()[i])
   assert r['doc']==i and r['ids']==ids and r['sha256']==hashlib.sha256((root/f'{i}.pt').read_bytes()).hexdigest()
  a,b=[load(m,f'trace{i}.pt') for m in ('single',mode)]
  a['logits'],b['logits']=[load(m,f'{i}.pt') for m in ('single',mode)]
  assert a.keys()==b.keys() and a['logits'].shape==(len(ids)-1,50304)
  for k,x in a.items():
   x=x.double();y=b[k].double()
   assert x.shape==y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
   mx=(x-y).abs().amax(1)
   rel=(x-y).norm(dim=1)/x.norm(dim=1).clamp_min(1e-20)
   cos=torch.cosine_similarity(x,y)
   d=dict(doc=i,stage=k,n=len(x),changed=int((mx>0).sum()),bad=int(((mx>.5)|(rel>.02)|(cos<.9998)).sum()),maxabs=float(mx.max()),topdiff='',min_gap='')
   if k.endswith('router') or k=='logits':
    t=8 if k.endswith('router') else 1
    z=x.topk(t+1)
    different=(z.indices[:,:t].sort(1).values!=y.topk(t).indices.sort(1).values).any(1)
    if t==1:different=x.argmax(1)!=y.argmax(1)
    d.update(topdiff=int(different.sum()),min_gap=float((z.values[:,t-1]-z.values[:,t])[different].min()) if different.any() else '')
   rows.append(d)
 with open(mode+'.csv','w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
 print(mode,'first change',next((r for r in rows if r['changed']),None),'first router set',next((r for r in rows if r['stage'].endswith('router') and r['topdiff']),None),'logits',[(k,sum(r[k] for r in rows if r['stage']=='logits')) for k in ('bad','topdiff','n')])
