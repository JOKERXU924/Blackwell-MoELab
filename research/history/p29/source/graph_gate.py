import torch,sys,json
from pathlib import Path
torch.set_num_threads(1)
def seq(root,i,roles):
 t=[torch.load(p,weights_only=True,map_location='cpu').reshape(1,-1) for r in roles for p in sorted((root/'live').glob(str(i)+r+'*.pt'))]
 x=torch.cat(t).double()
 assert x.shape==(8,50304) and x.isfinite().all()
 return x
a,b=map(Path,sys.argv[1:3])
for i in range(14):
 x=seq(a,i,['monoD'])
 for name,d,roles in [('eager_pd',a,['splitP','splitD']),('graph_mono',b,['monoD']),('graph_pd',b,['splitP','splitD'])]:
  y=seq(d,i,roles)
  m=float((x-y).abs().max())
  r=float(((x-y).norm(dim=1)/x.norm(dim=1)).max())
  c=float(torch.cosine_similarity(x,y).min())
  ok=bool(x.argmax(1).equal(y.argmax(1)))
  print(json.dumps(dict(i=i,arm=name,absmax=m,rel=r,cos=c,same=ok)))
  assert m<=.5 and r<=.02 and c>=.9998 and ok
