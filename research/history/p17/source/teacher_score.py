import torch,json,math,hashlib,csv
from pathlib import Path
torch.set_num_threads(2)
R=Path('raw')
D=Path('evidence/p15')
ids=json.load(open(D/'inputs.json'))
assert all(x[-1]==50279 for x in ids)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(name,i):
 d=D/name if name.startswith('q') else R/('teacher_'+name)
 z=list(map(json.loads,open(d/'rows.jsonl')))[i]
 f=d/f'{i}.pt'
 assert z['doc']==i and z['ids']==ids[i] and sha(f)==z['sha256']
 t=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
 assert t.shape==(len(ids[i])-1,50304)
 return t
out=[]
with open('teacher_tokens.csv','w') as stream:
 w=csv.writer(stream)
 w.writerow(['base','candidate','doc','target_pos','id','nll0','nll1','kl','top0','top1','gap0','gap1','absmax','relL2','cos','pass_bf16'])
 for base,cand in [('single','tp'),('single','epnative'),('epnative','ep'),('single','q0'),('q0','q64')]:
  data=[]
  for i,seq in enumerate(ids):
   a,b=get(base,i),get(cand,i)
   for j in range(0,len(seq)-1,8):
    u,v=[x[j:j+8].double() for x in (a,b)]
    x,y=u.log_softmax(-1),v.log_softmax(-1)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    kl=(x.exp()*(x-y)).sum(1)
    assert kl.min()>-1e-10
    for k,t in enumerate(seq[j+1:j+9]):
     def gap(z):return -float(z[k].topk(2).values.diff()[0])
     row=[-x[k,t].item(),-y[k,t].item(),kl[k].item(),int(u[k].argmax()),int(v[k].argmax()),gap(u),gap(v),float((u[k]-v[k]).abs().max())]
     rel=float((u[k]-v[k]).norm()/u[k].norm())
     cos=float(torch.cosine_similarity(u[k],v[k],0))
     row.extend([rel,cos,int(row[7]<=.5 and rel<=.02 and cos>=.9998)])
     data.append(row)
     w.writerow([base,cand,i,j+k+1,t]+row)
  n=len(data)
  p,q,k=[math.fsum(r[l] for r in data)/n for l in range(3)]
  out.append(dict(run_id=Path('id').read_text().strip()+'-quality-'+base+'-'+cand,base=base,candidate=cand,n=n,ppl0=math.exp(p),ppl1=math.exp(q),ratio=math.exp(q-p),kl=k,top_diff=sum(r[3]!=r[4] for r in data),maxabs=max(r[7] for r in data),relmax=max(r[8] for r in data),mincos=min(r[9] for r in data),fail_bf16=sum(1-r[10] for r in data) if cand!="q64" else ""))
with open('teacher_summary.csv','w') as f:
 w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
