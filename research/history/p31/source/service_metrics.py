"""All rates use P17 S2 clocks and identical job index; failed arrivals stay in denominators."""
import json,csv,sys,statistics as st
from pathlib import Path
home=Path(__file__).resolve().parent
v=home.parent
plan=json.load(open(v/'p17/steady/plan.json'))
def records(p):return list(map(json.loads,p.read_text().splitlines()))
def index(r):return r['round'],r['i']
ref={index(r):r for r in records(v/'p17/steady/raw/single.jsonl') if r['kind']=='open'}
res=[];out=[];previous={}
for name in sys.argv[1:]:
 d=v/name
 ep=name.startswith(("p26-","p28-","p30-","p31-"))
 for f in ('client.py','plan.json'):
  assert (d/f).read_bytes()==(v/'p17/steady'/f).read_bytes()
 k='ep' if ep else 'pd'
 run=(d/'id').read_text().strip()
 a=records(d/'raw'/(k+'.jsonl'))
 rr=[r for r in a if r['kind']=='open']
 assert len(a)==160 and len(rr)==150 and set(map(index,rr))==set(ref)
 assert all(r['status']=='ok' for r in a if r['kind']=='smoke')
 def member(r,t):return 1e9<=t-r['start']<4.5e9
 for r in rr:
  j=plan['jobs'][r['i']]
  assert r['plan']==r['start']+1000000*j['at_ms'] and r['run_id'].startswith(run)
  r['good']=False
  if r['status']!='ok':
   assert r['http']==429
   continue
  assert r['input']==j['n'] and r['echo'] and r['output']==len(r['ids'])==j['out']==sum(n for _,n in r['events'])
  t0,t1=r['events'][0][0],r['events'][-1][0]
  r['ttft']=(t0-r['send'])/1e6;r['tpot']=(t1-t0)/1e6/(j['out']-1);r['e2e']=(r['end']-r['send'])/1e6
  r['good']=r['ttft']<=350 and r['tpot']<=35 and r['e2e']<=1300
  for label,b in [('single',ref),('prior',previous.get(k,{}))]:
   if index(r) not in b:continue
   y=b[index(r)]
   if y['status']!='ok':continue
   if y['ids']!=r['ids']:
    diff=next(i for i,z in enumerate(zip(y['ids'],r['ids'])) if z[0]!=z[1])
    out.append([r['key'],y['key'],label,diff,r['ids'][diff],y['ids'][diff]])
 previous[k]={index(r):r for r in rr}
 c=[r for r in rr if member(r,r['plan'])]
 ok=[r for r in c if r['status']=='ok']
 assert len(c)==105
 num=sum(r['good'] for r in c)
 row=dict(run=run,scheduled=150,rejected=sum(r['status']!='ok' for r in rr),good_full=sum(r['good'] for r in rr),window_ok=len(ok),window_good=num,goodput=num/10.5,out_s=sum(n for r in rr if r['status']=='ok' for t,n in r['events'] if member(r,t))/10.5,lag_max=max(r['lag'] for r in rr),different_single=sum(r['ids']!=ref[index(r)]['ids'] for r in rr if r['status']=='ok'))
 for metric in ('ttft','tpot','e2e'):
  vals=[r[metric] for r in ok];row[metric+'_median']=st.median(vals);row[metric+'_p95']=st.quantiles(vals,n=100,method='inclusive')[94]
 res.append(row)
with (home/'service.csv').open('w') as f:
 w=csv.DictWriter(f,res[0]);w.writeheader();w.writerows(res)
with (home/'differences.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['key','reference','compare','position','actual','expected']);w.writerows(out)
