import sys,json,csv,statistics as st
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
args=sys.argv[1:] or [x.strip() for x in (D/'service.log').read_text().splitlines() if x.startswith('p31-')]
plan=json.load(open(D.parent/'p17/steady/plan.json'))
slo=list(plan['slo_ms'][k] for k in ['ttft','tpot','e2e'])
data=defaultdict(list)
for d in args:
 p=D.parent/d/'raw'
 arm=d.split('-')[1]
 q={r['key'][5:-2]:r['queue_ms'] for r in map(json.loads,next(p.glob('ep-P*.queue')).open()) if 'queue_ms' in r}
 for r in map(json.loads,open(p/'ep.jsonl')):
  if r['kind']!='open':continue
  assert r['status']=='ok' and r['lag']<=plan['max_lag_ms']
  a,b=r['events'][0][0],r['events'][-1][0]
  t=[(a-r['send'])/1e6,(b-a)/1e6/(r['output']-1),(r['end']-r['send'])/1e6]
  met=[v<=bound for v,bound in zip(t,slo)]
  for k in ('all',r['tag']):
   data[arm,k].append([*t,q[r['key']],all(met),*met])
with open(D/'workloads.csv','w') as f:
 out=csv.writer(f)
 out.writerow('arm,tag,n,ttft_p50_ms,tpot_p50_ms,e2e_p50_ms,engine_queue_p50_ms,all_good,ttft_good,tpot_good,e2e_good'.split(','))
 for (arm,k),a in sorted(data.items()):
  cols=list(zip(*a))
  out.writerow([arm,k,len(a),*[st.median(x) for x in cols[:4]],*[sum(x) for x in cols[4:]]])
