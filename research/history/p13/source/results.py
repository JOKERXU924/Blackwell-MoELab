import json,statistics as st
from pathlib import Path
def read(p):return list(map(json.loads,open(p)))
def dist(a):
 a=sorted(a)
 return dict(n=len(a),median=st.median(a),p95=a[round((len(a)-1)*.95)],max=max(a))
events=read('raw/gateway.jsonl')
gold={x['i']:x['ids'] for x in read('../raw/single/requests.jsonl') if x['c']==1}
P=read('raw/P.jsonl')
D=read('raw/D.jsonl')
for folder in ['raw/uncached/1p1d','raw/1p1d']:
 if not Path(folder).exists():continue
 for c in [1,8]:
  requests=[x for x in read(folder+'/requests.jsonl') if x['round'] and x['c']==c]
  if not requests:continue
  keys={x['id']+'-0' for x in requests}
  done=[x for x in D if x['key'] in keys and x['event']=='DONE']
  scheduled={k:[e['n'] for e in D if e['key']==k and e['event']=='scheduled'] for k in keys}
  release=[x for x in P if x['key'] in keys and x['event']=='release']
  speeds=[]
  for i in [1,2,3]:
   rows=[x for x in requests if x['round']==i]
   if rows:speeds.append(len(rows)*32e9/(max(x['end'] for x in rows)-min(x['start'] for x in rows)))
  def stat(f):return dist([f(x)/1e6 for x in requests])
  print(json.dumps(dict(folder=folder,c=c,n=len(requests),errors=sum(bool(x['error']) for x in requests),different=[(x['round'],x['i']) for x in requests if x['ids']!=gold[x['i']]],rounds=speeds,tok_s=st.median(speeds),ttft=stat(lambda x:x['times'][0]-x['start']),tpot=stat(lambda x:(x['times'][-1]-x['times'][0])/31),itl=dist([(v-u)/1e6 for x in requests for u,v in zip(x['times'],x['times'][1:])]),e2e=stat(lambda x:x['end']-x['start']),xfer_ms=dist([x['elapsed_us']/1000 for x in done]),bytes=sum(x['bytes'] for x in done),released=len(release),fallback=len(keys-{x['key'] for x in done}),full_recompute=sum(sum(a)>=128 for a in scheduled.values()),unexpected_schedule=sum(a!=[1]*31 for a in scheduled.values()))))
