import torch,json,sys,csv
from pathlib import Path
torch.set_num_threads(2)
arm=sys.argv[1]
ref=json.load(open('../p28/stable_base.json'))
assert len(ref)==150 and sum(map(len,ref.values()))==5040 and ref==json.load(open('../p28/stable_direct.json'))
for schedule in ('base','direct'):
 t=arm+'_'+schedule
 assert json.load(open(t+'.json'))==ref
 info=json.load(open(t+'.stats'))
 base='../p32/bmm_'+schedule
 seq=info[0]['steps']
 assert seq==json.load(open(base+'.stats'))[0]['steps']
 assert len(seq)==len(json.load(open(schedule+'.json'))[1])
 assert info[0]['replay']==info[1]['replay'] and (info[0]['replay']>0)==(arm!='bmm')
 def read(tag):
  path=Path(tag+'.f32')
  size=sum(seq)*50304
  assert path.stat().st_size==size*4
  return torch.from_file(str(path),size=size).view(-1,50304)
 x,y=read(base),read(t)
 rows=[]
 for i in range(0,len(x),128):
  if torch.equal(x[i:i+128],y[i:i+128]) and torch.isfinite(x[i:i+128]).all() and (x[i:i+128].abs().amax(1)>0).all():
   rows.extend([j,0.,0.,1.,0] for j in range(i,min(i+128,len(x))))
   continue
  a,b=x[i:i+128].double(),y[i:i+128].double()
  delta=(a-b).abs()
  for j,(err,rel,cos,diff) in enumerate(zip(delta.amax(1),delta.norm(dim=1)/a.norm(dim=1),torch.cosine_similarity(a,b),a.argmax(1)!=b.argmax(1))):
   rows.append([i+j,float(err),float(rel),float(cos),int(diff)])
 with open(t+'.csv','w') as f:
  w=csv.writer(f);w.writerow(['row','absmax','rel_l2','cos','top1_diff']);w.writerows(rows)
 print(t,len(seq),len(rows),info[0]['replay'],max(r[1] for r in rows),max(r[2] for r in rows),min(r[3] for r in rows),sum(r[4] for r in rows))
 assert all(m<=.5 and r<=.02 and c>=.9998 and not d for _,m,r,c,d in rows)
