import csv,sys,statistics,json
from collections import defaultdict
from pathlib import Path
d=Path(sys.argv[1])
base='blas' if d.name=='fp' else 'halfblas'
S={x['id']:x for x in csv.DictReader(open('shapes.csv'))}
T=defaultdict(lambda:defaultdict(list))
for x in csv.DictReader(open(d/'r0/raw.csv')):
 assert S[x['id']]['set']!='holdout'
 T[x['id']][x['backend']].append(float(x['event_ms']))
assert len(T)==35
f={}
for k,t in T.items():
 assert all(len(v)==11 for v in t.values())
 med={b:statistics.median(v) for b,v in t.items()}
 win=min(med,key=med.get)
 gain=med[base]/med[win]
 f[k]=[win if gain>=1.05 else base,k,gain]
for k,x in S.items():
 if k in f:continue
 def dist(j):
    y=S[j]
    return (int(y['N']!=x['N'] or y['K']!=x['K']),abs(int(y['M'])-int(x['M'])),abs(int(y['N'])-int(x['N']))+abs(int(y['K'])-int(x['K'])),j)
 src=min((j for j in T if S[j]['batch']=='1' and bool(int(S[j]['K'])%4)==bool(int(x['K'])%4)),key=dist)
 b=f[src][0]
 if b=='gemv' and x['M']!='1':b=base
 f[k]=[b,src,f[src][2]]
with open(d/'frozen.json','x') as out:json.dump(f,out,indent=2)
for k,(b,src,gain) in f.items():
 if b!=base or k!=src:print(k[:19],b,round(gain,2))
