# Public snapshot: configure the independent CUDA experiment root explicitly.
import os as _env
from pathlib import Path as _LabPath
__lab_root = _LabPath(_env.environ['MOELAB_CUDA_ROOT'])
import csv,json,math,statistics as st
from pathlib import Path
from collections import defaultdict
E=Path(__file__).resolve().parent
G=__lab_root / 'p27'
def rows(f):return list(csv.DictReader(f.open()))
def stats(name,g):
 with (E/(name+'.csv')).open('w') as f:
  w=csv.writer(f)
  w.writerow(['metric','arm','n','median','p95','ratio_to_base'])
  for (k,a),v in sorted(g.items()):
   ref=st.median(g[k,'0'])
   m=st.median(v)
   w.writerow([k,a,len(v),m,st.quantiles(v,n=100,method='inclusive')[94],ref/m])
   print(k,a,len(v),round(m,4),round(ref/m,4))
g=defaultdict(list)
for i,a in enumerate(['base','norm','direct']):
 r=list(map(json.loads,(E/'raw'/(a+'.jsonl')).read_text().splitlines()))
 assert len(r)==272 and sum(x['n'] for x in r)==1102 and all(x['maxabs']==0 and not x['bad'] and not x['diff'] for x in r)
 for x in rows(E/'raw/bench.csv'):
  if x['arm']==a:
   for key in ('ttft','tpot','e2e'):g[key,str(i)].append(float(x[key]))
assert len(g)==9 and all(len(v)==48 for v in g.values())
stats('ep',g)
for i in [1,2]:
 x=rows(G/f'{i}.csv')
 assert len(x)==19779 and sum(int(t['numel']) for t in x)==95866304 and all(float(t['max_abs'])==0 for t in x)
r=rows(G/'logits.csv')
assert len(r)==135 and all(float(x['maxabs'])==0 for x in r)
g=defaultdict(list)
for x in rows(G/'times.csv'):
 if x['step']=='1':continue
 k=('ttft' if x['step']=='0' else 'decode')+x['n']
 g[k,x['arm']].append(float(x['ms']))
assert len(g)==30 and all(len(v)==(9 if k.startswith('ttft') else 63) for (k,_),v in g.items())
stats('engine',g)
g=defaultdict(list)
for x in rows(G/'events.csv'):g[x['stage']+x['m'],x['path']].append(float(x['us']))
assert len(g)==10 and all(len(v)==90 for v in g.values())
stats('operator',g)
