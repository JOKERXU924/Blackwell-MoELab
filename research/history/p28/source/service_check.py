import sys,json,csv
from pathlib import Path
D=Path(__file__).resolve().parent
ref=json.load(open(D/'stable_base.json'))
assert ref==json.load(open(D/'stable_direct.json'))
def service(name):
 d=D.parent/name
 a=[r for r in map(json.loads,open(d/'raw/ep.jsonl')) if r['kind']=='open']
 assert len(a)==150 and all(r['status']=='ok' for r in a)
 return {str(r['round']*50+r['i']):r['ids'] for r in a}
rows=[]
for name in sys.argv[1:]:
 out=service(name)
 for k,a in out.items():
  b=ref[k]
  assert len(a)==len(b)
  pos=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
  rows.append([name,k,pos,a[pos] if pos!=None else '',b[pos] if pos!=None else ''])
 print(name,'different from split replay',sum(out[k]!=ref[k] for k in ref),'inconsistent jobs',sum(len({tuple(out[str(i+j)]) for j in [0,50,100]})>1 for i in range(50)))
with open(D/'live.csv','w') as f:
 w=csv.writer(f);w.writerow(['directory','key','first_position','service','stable_replay']);w.writerows(rows)
