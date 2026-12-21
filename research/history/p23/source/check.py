import csv,json,torch
def load(mode):
 a=list(map(json.loads,open('raw/'+mode+'.jsonl')))
 assert a[-1]['final']['free']==255
 rec={r['batch']['tag']:next(iter(r['batch']['ys'].values())) for r in a if 'batch' in r}
 assert len(rec)==13 and any('abort' in r for r in a)
 if mode.endswith('_ng'):
  assert sum(len(x['draft']) for r in a for x in r.get('rows',[]))>0
 return torch.load('raw/'+mode+'.pt',map_location='cpu',weights_only=True),rec
with open('quality.csv','w') as f:
 w=csv.writer(f);w.writerow(['mode','bad','n','diff','cold_hot_equal'])
 for name in ['native','apc']:
  a,u=load(name);b,v=load(name+'_ng')
  bad=n=0
  assert a.keys()==b.keys()
  for k,x in a.items():
   x=x.double();y=b[k].double()
   assert x.shape==y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
   bad+=int((((x-y).abs().amax(1)>.5)|((x-y).norm(dim=1)>.02*x.norm(dim=1))|(torch.cosine_similarity(x,y)<.9998)).sum())
   n+=len(x)
  diff=[k for k in u if u[k]!=v[k]]
  w.writerow([name,bad,n,diff,v['cold']==v['hot']])
  print(name,bad,n,diff,v['cold']==v['hot'])
  assert n==55 and not bad and not diff
