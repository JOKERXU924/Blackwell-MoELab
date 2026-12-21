"""Complementary checks on all deployments and overlapping SLO misses."""
from analyse import D,V,write
from measure import plan,read
import csv,collections
pts={r['run']:r for r in csv.DictReader(open(D/'points.csv'))}
recs=collections.defaultdict(list)
for r in csv.DictReader(open(D/'requests.csv')):
 if r['window']=='True':recs[r['run_id']].append(r)
assert set(pts)==set(recs)
rows=[]
for run,p in pts.items():
 batch=recs[run]
 assert len(batch)==int(p['window_n'])
 errors=collections.Counter()
 for r in batch:
  causes=['failed'] if r['status']!='ok' else [k for k,v in plan['slo_ms'].items() if float(r[k])>v]
  assert (not causes)==(r['good']=='True')
  errors.update(causes)
  errors['multiple']+=int(len(causes)>1)
  errors['pass']+=int(not causes)
 assert errors['pass']==int(p['good'])
 rows.append(dict(run=run,valid=p['valid'],n=len(batch),**{k:errors[k] for k in ('pass','failed','ttft','tpot','e2e','multiple')}))
write('misses',rows)
for d in (V/l for l in (D/'service.log').read_text().splitlines() if l.startswith('p32-')):
 log=next((d/'raw').glob('ep-P-*.log')).read_text(errors='replace')
 for f in list((D/'moelab_ep').glob('*.py'))+[D/'stable.py',D/'parity.py']:
  assert (d/f.relative_to(D)).read_bytes()==f.read_bytes()
 assert (d/'queue17.py').read_bytes()==(V/'p17/queue17.py').read_bytes()
 assert (d/'modes.sh').read_bytes()==(V/'p17/modes.sh').read_bytes()
 assert all(x in log for x in ["'tensor_parallel_size': 2","'enable_expert_parallel': True","'dtype': 'bfloat16'","'num_gpu_blocks_override': 256","'max_num_seqs': 8","'max_num_batched_tokens': 1024"])
 assert len({x['key'] for x in read(d/'raw/ep.jsonl')})==len(read(d/'raw/ep.jsonl'))
 print(d.name,'OK')
