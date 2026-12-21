import csv,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent
def read(s):return list(csv.DictReader(open(D/(s+'.csv'))))
pts=read('points')
arms=list(dict.fromkeys(r['arm'] for r in pts))
valid=[p for p in pts if p['valid']=='True']
keys=['out_s','complete_rps','queue50','queue95','drift_ms','ttft50','ttft95','tpot50','tpot95','long50','long95','long_e2e_pass','long_good','goodput']
def point(a,hz,phase):
 r=[p for p in valid if p['arm']==a and int(p['rate'])==hz and p['phase']==phase]
 assert len(r)==1
 return r[0]
def delta(x,y,k):return float(y[k])-float(x[k])
def save(name,items):
 with open(D/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
out=[]
for phase,hz in [('sweep',10),('sweep',11),('sweep',12),('confirm',11),('confirm',12)]:
 p={a:point(a,hz,phase) for a in arms}
 pairs=[('graph','mixed'),('fusion','expert'),('graph','fusion'),('mixed','expert'),('graph','expert')]
 if 'trim' in p:pairs.append(('expert','trim'))
 if 'fix' in p:pairs+=[('trim','fix'),('expert','fix'),('graph','fix')]
 if 'tile' in p:pairs+=[('fix','tile'),('expert','tile')]
 if 'local' in p:pairs+=[('expert','local')]
 for x,y in pairs:
  out.append(dict(phase=phase,rate=hz,source=x,target=y,**{k:delta(p[x],p[y],k) for k in keys}))
 for title,x,y,u,v in [('projection','graph','mixed','fusion','expert'),('fusion','graph','fusion','mixed','expert'),('interaction','graph','mixed','fusion','expert')]:
  out.append(dict(phase=phase,rate=hz,source='factorial',target=title,**{k:(delta(p[u],p[v],k)-delta(p[x],p[y],k) if title=='interaction' else (delta(p[x],p[y],k)+delta(p[u],p[v],k))/2) for k in keys}))
save('effects',out)
for folder in ['p33fix','p33tile']:
 if not (D.parent/folder/'combine0.csv').exists():continue
 times={}
 for rank in [0,1]:
  for r in csv.DictReader(open(D.parent/folder/('combine%d.csv'%rank))):
   assert float(r['maxabs'])==0
   key=(int(r['rows']),int(r['round']),r['path'])
   times.setdefault(key,[]).append(float(r['us']))
 assert len(times)==320 and all(len(x)==2 for x in times.values())
 summary=[]
 for n in sorted({k[0] for k in times}):
  a,b=[st.median(max(times[n,i,m]) for i in range(16)) for m in ('old','new')]
  summary.append(dict(rows=n,allreduce_us=a,split_us=b,ratio=a/b))
 save('combine_'+folder,summary)
