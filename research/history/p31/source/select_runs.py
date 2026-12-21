"""Apply only the frozen client launch-lag criterion; never filter on speed or SLO."""
import json,csv,sys
from pathlib import Path
D=Path(__file__).resolve().parent
limit=json.loads((D.parent/'p17/steady/plan.json').read_text())['max_lag_ms']
names=[s for s in (D/'service.log').read_text().splitlines() if s.startswith('p31-')]
good=[];missing={a:2 for a in ['bmm','graph','mixed','expert']}
out=[]
for name in names:
 d=D.parent/name
 if '--partial' in sys.argv and not (d/'raw/ep.jsonl').exists():continue
 a=[x for x in map(json.loads,(d/'raw/ep.jsonl').open()) if x['kind']=='open']
 if len(a)!=150:
  if '--partial' in sys.argv:continue
  raise RuntimeError(name)
 assert all(r['status']=='ok' for r in a)
 bad=[x for x in a if x['lag']>limit]
 out.append([name,(d/'id').read_text().strip(),len(bad),max(x['lag'] for x in a),[x['key'] for x in bad]])
 if not bad:
  good.append(name)
  missing[name.split('-')[1]]-=1
with (D/'arrival_gate.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['dir','run_id','late','max_ms','late_keys']);w.writerows(out)
(D/'accepted.txt').write_text(''.join(n+'\n' for n in good))
assert min(missing.values())>=0
print(' '.join(k for k,v in missing.items() for _ in range(v)))
