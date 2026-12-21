from lease import *
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
limits=json.load(open('../p11/limits.json'))['logits']
for line in open('raw/check.jsonl'):
 x=json.loads(line)
 def ids(r):return (ids('p') if r=='d' else [])+x[r]['choices'][0]['token_ids']
 def load(label):
  return torch.cat([torch.load(f,weights_only=True).reshape(1,-1) for f in sorted(root.glob(x['g']+label+'*.pt'))]).float()
 m,d,p=map(load,['mono','D','P'])
 d=torch.cat([p,d])
 assert len(d)==len(m)==8 and len(p)==1
 for label,y in [('P',p),('D',d)]:
  a=m[:len(y)]
  delta=y-a
  assert torch.isfinite(delta).all()
  result=dict(n=x['n'],role=label,shape=list(y.shape),tokens=ids(label.lower())==ids('m')[:len(y)],max_abs=delta.abs().amax(1).tolist(),relative_l2=(delta.norm(dim=1)/a.norm(dim=1)).tolist(),cos=F.cosine_similarity(a.double(),y.double()).clamp(-1,1).tolist(),gap=torch.topk(a,2).values.diff().abs().flatten().tolist())
  result['ok']=result['tokens'] and max(result['max_abs'])<=limits['max_abs'] and max(result['relative_l2'])<=limits['relative_l2'] and min(result['cos'])>=limits['cos_min']
  print(json.dumps(result))
