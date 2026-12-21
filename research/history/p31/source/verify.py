import hashlib,json,csv
from pathlib import Path
D=Path(__file__).resolve().parent
ref=json.loads((D.parent/'p28/stable_base.json').read_text())
assert len(ref)==150 and sum(map(len,ref.values()))==5040 and ref==json.loads((D.parent/'p28/stable_direct.json').read_text())
for s in ('base','direct'):
 assert (D/(s+'.json')).read_bytes()==(D.parent/'p30'/(s+'.json')).read_bytes()
for arm in ['bmm','graph','mixed','expert']:
 for s,n,r in [('base',5040,600),('direct',5043,627)]:
  t=D/(arm+'_'+s)
  assert json.loads(t.with_suffix('.json').read_text())==ref
  stats=json.loads(t.with_suffix('.stats').read_text())
  assert len(stats)==2 and all(x['replay']==(0 if arm=='bmm' else r) for x in stats)
  if arm in ('mixed','expert'):
   assert all(sum(v for k,v in x['counters'].items() if 'mixed' in k)>0 for x in stats)
  rows=list(csv.DictReader(t.with_suffix('.csv').open()))
  assert len(rows)==n and all(float(x['absmax'])==0 and float(x['rel_l2'])==0 and float(x['cos'])>=.9998 and x['top1_diff']=='0' for x in rows)
  print(t.name,n,'logits rows, exact; replay count',stats[0]['replay'])
edge=list(csv.DictReader((D/'edges.csv').open()))
assert len(edge)==78 and all(float(x['absmax'])==0 for x in edge)
print('All gates passed. S2 sha256',hashlib.sha256((D.parent/'p17/steady/plan.json').read_bytes()).hexdigest())
