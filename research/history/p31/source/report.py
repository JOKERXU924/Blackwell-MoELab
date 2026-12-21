from pathlib import Path
import sys,json,csv,statistics as st,subprocess,hashlib,collections
D=Path(__file__).resolve().parent
V=D.parent
args=sys.argv[1:] or [x.strip() for x in (D/'service.log').read_text().splitlines() if x.startswith('p31-')]
assert args and len(set(args))==len(args)
for tool in ('service_metrics','service_check','breakdown'):
 subprocess.run([sys.executable,str(D/(tool+'.py')),*args],check=True)
plan=json.loads((V/'p17/steady/plan.json').read_text())
ref=json.loads((V/'p28/stable_base.json').read_text())
assert ref==json.loads((D/'bmm_base.json').read_text())==json.loads((D/'bmm_direct.json').read_text())
group=collections.defaultdict(list)
served=list(csv.DictReader((D/'service.csv').open()))
for name,stat in zip(args,served,strict=True):
 d=V/name
 arm=name.split('-')[1]
 assert stat['run']==(d/'id').read_text().strip()
 raw=[r for r in map(json.loads,(d/'raw/ep.jsonl').open()) if r['kind']=='open']
 assert len(raw)==150 and float(stat['lag_max'])<=plan['max_lag_ms'],name
 assert all(x['status']=='ok' and x['ids']==ref[str(x['round']*50+x['i'])] for x in raw),name
 for f in ('modes.sh','queue17.py'):
  assert (d/f).read_bytes()==(V/'p17'/f).read_bytes()
 log=next((d/'raw').glob('ep-P-*.log')).read_text(errors='replace')
 for rank in [0,1]:
  assert f'P26 ready {rank} stable' in log
  assert (f'Worker_TP{rank}_EP{rank}' in log)
  assert any(f'Worker_TP{rank}_EP{rank}' in z and 'P30 batched' in z for z in log.splitlines())
 assert ('Graph capturing finished' in log)==(arm!='bmm')
 if arm in ('mixed','expert'):assert 'P31 grouped' in log
 if arm=='expert':assert 'P31 fused' in log
 group[arm].append((stat,raw))
def stats(trials):
 n=len(trials)
 rows=[x for s,r in trials for x in r if 1e9<=x['plan']-x['start']<4.5e9]
 assert len(rows)==105*n
 v=collections.defaultdict(list)
 for x in rows:
  ev=x['events']
  v['ttft'].append((ev[0][0]-x['send'])/1e6)
  v['tpot'].append((ev[-1][0]-ev[0][0])/1e6/(x['output']-1))
  v['e2e'].append((x['end']-x['send'])/1e6)
 good=sum(int(s['good_full']) for s,_ in trials)
 out=dict(scheduled=150*n,good=good,slo_pct=100*good/(150*n),window=len(rows),output_s=st.mean(float(s['out_s']) for s,_ in trials),goodput=st.mean(float(s['goodput']) for s,_ in trials))
 for metric,vals in v.items():
  out[metric+'_p50']=st.median(vals)
  out[metric+'_p95']=st.quantiles(vals,n=100,method='inclusive')[94]
 return out
result=[dict(arm=k,**stats(t)) for k,t in group.items()]
with (D/'pooled.csv').open('w') as f:
 w=csv.DictWriter(f,result[0]);w.writeheader();w.writerows(result)
print(json.dumps(result,indent=2))
print('S2 SHA256',hashlib.sha256((V/'p17/steady/plan.json').read_bytes()).hexdigest())
