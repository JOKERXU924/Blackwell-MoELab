import sys,torch,json,csv,glob
torch.set_num_threads(2)
fork=json.load(open('fork.json'))
def load(d,k):
 data=[]
 for rank in (0,1):
  parts=sorted([torch.load(f,map_location='cpu',weights_only=True) for f in glob.glob(f'{d}/{rank}_{k}_*.pt')],key=lambda x:x['start'])
  p=parts[-1]
  kv=torch.cat([v['kv'] for v in parts],1)
  assert torch.equal(kv,p['past']),(d,k,'cache read')
  data.append((kv,torch.cat([v['routes'] for v in parts],1),torch.cat([v['att'] for v in parts],1)))
 assert torch.equal(data[0][1],data[1][1])
 return torch.cat([v[0] for v in data],3),data[0][1],torch.cat([v[2] for v in data],2),p['logits'].double(),[v['total'] for v in parts]
def first(t):
 z=t.nonzero()
 return z[0].tolist() if len(z) else []
def top(x):
 v,i=x.sort(descending=True,stable=True)
 return [i[0].item(),i[1].item(),v[0].item(),v[1].item(),(v[0]-v[1]).item()]
a,b=sys.argv[1:3]
rows=[]
for k,pos in fork.items():
 x,r,h,y,n=load(a,k);u,s,g,z,m=load(b,k)
 assert torch.isfinite(y).all() and torch.isfinite(z).all()
 diff=(y-z).abs().max().item()
 rel=((y-z).norm()/y.norm()).item()
 cos=torch.cosine_similarity(y,z,0).item()
 ids=(r[:,:,:8]!=s[:,:,:8]).any(-1)
 change=(r[:,:,:8].sort().values!=s[:,:,:8].sort().values).any(-1)
 w=(r[:,:,8:]-s[:,:,8:]).abs().max().item()
 row=dict(key=k,round=int(k)//50,job=int(k)%50,position=pos,A=top(y),B=top(z),same=y.argmax().item()==z.argmax().item(),absmax=diff,rel=rel,cos=cos,pass_gate=diff<=.5 and rel<=.02 and cos>=.9998,kv_first=first((x!=u).flatten(2).any(2)),kv_max=(x-u).abs().max().item(),att_first=first((h!=g).any(-1)),route_first=first(ids),set_first=first(change),set_changes=int(change.sum()),weight_max=w,route_at_fork=int(change[:,-1].sum()),length=x.shape[1],A_M=n,B_M=m)
 rows.append(row)
with open(a.replace('../p28/','P28_')+'-vs-'+b+'.csv','w') as f:
 out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)
print(a,b,len(rows),*[sum(bool(x[k]) for x in rows) for k in ('same','pass_gate','kv_first','att_first','route_first','set_first')])
