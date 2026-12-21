import json,httpx,time,torch
from pathlib import Path
torch.set_num_threads(2)
jobs=json.load(open('plan.json'))['jobs']
root=Path('live')
with httpx.Client(timeout=40,trust_env=False) as c:
 for i in range(180):
  try:
   for port in [18751,18752]:c.get(f'http://127.0.0.1:{port}/health').raise_for_status()
   break
  except httpx.HTTPError:time.sleep(1)
 else:raise RuntimeError('servers not ready')
 for i,ids in enumerate([x['ids'] for x in jobs[:5]]+[jobs[1]['ids'][:n] for n in [2,15,16,17,31,32,65,127,128]]):
  def call(pd):
   name=str(i)+('split' if pd else 'mono')
   roles='PD' if pd else 'D'
   for r in roles:(root/(r+'.capture')).write_text(name+r)
   try:
    resp=c.post('http://127.0.0.1:'+('18750' if pd else '18752')+'/v1/completions',json=dict(model='olmoe',prompt=ids,max_tokens=8,ignore_eos=True,temperature=0,return_token_ids=True),headers={'X-Request-Id':name})
    resp.raise_for_status()
   finally:
    for r in roles:(root/(r+'.capture')).unlink()
   vals=[torch.load(f,weights_only=True).reshape(1,-1).double() for r in roles for f in sorted(root.glob(name+r+'*.pt'))]
   x=torch.cat(vals)
   out=resp.json()['choices'][0]['token_ids']
   assert x.shape==(8,50304) and x.isfinite().all() and x.argmax(1).tolist()==out
   return x
  a=call(False);b=call(True)
  m=float((a-b).abs().max());r=float(((a-b).norm(dim=1)/a.norm(dim=1)).max());cs=float(torch.cosine_similarity(a,b).min())
  print(json.dumps(dict(i=i,n=len(ids),absmax=m,relative=r,cos=cs,same=a.argmax(1).equal(b.argmax(1)))),flush=True)
  assert m<=.5 and r<=.02 and cs>=.9998 and a.argmax(1).equal(b.argmax(1))
