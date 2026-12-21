"""Reconstruct matched TTFT and time to first scheduling from the P17 HTTP + engine records."""
from pathlib import Path
import json,csv,sys,statistics as st
from collections import defaultdict
D=Path(__file__).resolve().parent
V=D.parent
args=sys.argv[1:] or [x.strip() for x in (D/'service.log').read_text().splitlines() if x.startswith('p31-')]
plan=json.loads((V/'p17/steady/plan.json').read_text())
groups=defaultdict(list)
records=[]
for name in args:
 d=V/name
 arm=name.split('-')[1]
 q={r['key'][5:-2]:r for r in map(json.loads,next((d/'raw').glob('ep-P.queue')).open()) if 'queue_ms' in r}
 for r in map(json.loads,(d/'raw/ep.jsonl').open()):
  if r['kind']!='open':continue
  z=q[r['key']]
  assert not z['async_on'] and not z['apc'] and z['chunk']
  t0,t1=r['events'][0][0],r['events'][-1][0]
  assert r['send']<=z['t']<=t0
  row=dict(arm=arm,run=r['run_id'],key=r['key'],i=r['i'],tag=r['tag'],window=int(1e9<=r['plan']-r['start']<4.5e9),
   queue=z['queue_ms'],ttft=(t0-r['send'])/1e6,tpot=(t1-t0)/1e6/(r['output']-1),e2e=(r['end']-r['send'])/1e6,
   waiting=z['waiting'],running=z['running'],first_n=z['first_n'],lag=r['lag'])
  row['slo']=int(all(row[k]<=limit for k,limit in plan['slo_ms'].items()))
  row['other_ttft']=row['ttft']-row['queue']
  records.append(row)
  for tag in ['all',r['tag']]:
   groups[arm,tag,'full'].append(row)
   if row['window']:groups[arm,tag,'steady'].append(row)
def write(name,items):
 with (D/name).open('w') as f:
  w=csv.DictWriter(f,items[0]);w.writeheader();w.writerows(items)
write('requests.csv',records)
summary=[]
for (arm,tag,scope),rows in groups.items():
 r=dict(arm=arm,tag=tag,scope=scope,n=len(rows),good=sum(x['slo'] for x in rows))
 for key in ['queue','ttft','other_ttft','tpot','e2e','waiting']:
  data=[x[key] for x in rows]
  r[key+'50']=st.median(data)
  r[key+'95']=st.quantiles(data,n=100,method='inclusive')[94]
 summary.append(r)
write('latency.csv',summary)
for s in summary:
 if s['tag']=='all' and s['scope']=='steady':
  print(s['arm'],s['n'],*[round(s[k],2) for k in ['queue50','queue95','ttft50','ttft95','tpot50','tpot95']])
