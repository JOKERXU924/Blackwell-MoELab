import json,csv,sys,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent
transfer={r['key']:r for r in csv.DictReader(open(D/'transfers.csv'))}
res=[]
for name in sys.argv[1:]:
 p=D.parent/name
 rr=[r for r in map(json.loads,open(p/'raw/pd.jsonl')) if r['kind']=='open']
 assert len(rr)==150
 for tag in sorted({x['tag'] for x in rr}):
  group=[x for x in rr if x['tag']==tag]
  vals=[]
  for x in group:
   if x['status']!='ok':continue
   t=x['events']
   vals.append([(t[0][0]-x['send'])/1e6,(t[-1][0]-t[0][0])/1e6/(x['output']-1),(x['end']-x['send'])/1e6,float(transfer[x['key']]['read'])])
  assert len(group)==30
  hit=sum(all(a<=b for a,b in zip(v,[350,35,1300])) for v in vals)
  res.append([(p/'id').read_text().strip(),tag,len(group),len(vals),hit,*[sum(x>t for x in v) for v,t in zip(zip(*vals),[350,35,1300])],*[round(st.median(v),3) for v in zip(*vals)]])
with open(D/'slo.csv','w') as f:
 w=csv.writer(f);w.writerow('run,tag,n,ok,good,miss_ttft,miss_tpot,miss_e2e,ttft50,tpot50,e2e50,read50'.split(','));w.writerows(res)
