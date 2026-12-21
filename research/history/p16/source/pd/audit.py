import json,csv,statistics as st
from collections import defaultdict
from pathlib import Path
R=Path('raw')
def rows(m):return list(map(json.loads,open(R/(m+'.jsonl'))))
def index(m):
    a=defaultdict(lambda:defaultdict(list))
    for r in rows(m):a[r['key']][r.get('event',r.get('state'))].append(r)
    return a
p,d,g=map(index,['P','D','gateway'])
jobs=[x for x in rows('gateway') if x['state']=='completed']
measure=[]
client=[(m,x) for m in ['pd','pdng'] for x in rows(m)]
for (m,x),j in zip(client,jobs,strict=True):
    k=j['key']
    assert x['ids']==j['tokens']
    a,b=p[k],d[k]
    assert len(a['notification'])==len(a['release'])==len(b['DONE'])==len(b['submit'])==1
    assert b['receive'][0]['remote']==a['finish'][0]['blocks']
    y=b['DONE'][0]
    z=b['positions'][0]
    assert y['backend']=='UCX' and y['bytes']==((z['remote']+15)//16)*2097152
    assert b['scheduled'][0]['n']==1 and y['t']<=b['scheduled'][0]['t']
    assert z['remote']==g[k]['kv_ready'][0]['n'] and z['local']==0
    assert x['ids'][0]==z['first']
    measure.append(dict(mode=m,key=k,work=x['tag'],tokens=len(x['ids']),equal=x['equal'],stream=x['stream'],TTFT=x['ttft'],TPOT=x['tpot'],tps=x['tps'],payload=y['bytes'],transfer_us=y['elapsed_us'],D_schedule=[l['n'] for l in b['scheduled']]))
with open('transfer.csv','w') as f:
    w=csv.DictWriter(f,measure[0]);w.writeheader();w.writerows(measure)
for m in ['pd','pdng']:
    for k in ['repeat','novel']:
        sub=[r for r in measure if r['mode']==m and r['work']==k and r['stream']]
        print(m,k,[round(st.median(x[a] for x in sub),3) for a in ['TTFT','TPOT','tps','transfer_us']],sum(x['equal'] for x in sub))
