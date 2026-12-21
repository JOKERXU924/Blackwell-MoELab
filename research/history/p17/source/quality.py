import json,torch,hashlib,csv,math
from pathlib import Path
D=Path('evidence/p15')
torch.set_num_threads(2)
ids=json.load(open(D/'inputs.json'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(g,i,x):
 d=D/('q'+str(g))
 m=list(map(json.loads,open(d/'rows.jsonl')))[i]
 p=d/f'{i}.pt'
 assert m['doc']==i and m['ids']==x and sha(p)==m['sha256']
 z=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
 assert z.shape==(len(x)-1,50304)
 return z
rows=[]
for i,x in enumerate(ids):
 a,b=read(0,i,x),read(64,i,x)
 for j in range(0,len(x)-1,8):
  A,B=[v[j:j+8].double().log_softmax(-1) for v in (a,b)]
  kl=(A.exp()*(A-B)).sum(1)
  assert torch.isfinite(A).all() and torch.isfinite(B).all() and kl.min()>-1e-10
  for k,t in enumerate(x[j+1:j+9]):
   rows.append([i,j+k,t,-A[k,t].item(),-B[k,t].item(),kl[k].item(),int(A[k].argmax()),int(B[k].argmax())])
with open('quality.csv','w') as f:
 w=csv.writer(f);w.writerow(['doc','logit_pos','target','nll_base','nll_w8','kl','top_base','top_w8']);w.writerows(rows)
n=len(rows)
p,q,k=[math.fsum(r[i] for r in rows)/n for i in (3,4,5)]
s=dict(run_id=Path('id').read_text().strip()+'-P15-rescore',ids=sha(D/'inputs.json'),corpus=sha(D/'corpus.txt'),n=n,ppl_base=math.exp(p),ppl_w8=math.exp(q),ratio=math.exp(q-p),kl=k,top_diff=sum(x[-1]!=x[-2] for x in rows))
print(s)
json.dump(s,open('quality.json','w'),indent=2)
