import json,csv,statistics as st,math
import torch
from collections import Counter, defaultdict
from pathlib import Path
R=Path('raw')
def read(m,ext='jsonl'):return [json.loads(l) for l in open(R/(m+'.'+ext))]
def csvout(name,rows):
    if not rows:return
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def perf(m):
    data=defaultdict(list)
    for x in read(m,'perf'):
        if not x['j']:continue
        t=x['times'].values()
        count=sum(map(len,x['ys'].values()))
        data[x['tag'],x['b']].append(dict(tokens=count,tps=count*1000/x['ms'],ttft=st.mean(a[0][0] for a in t),tpot=st.mean((a[-1][0]-a[0][0])/(sum(z[1] for z in a)-1) for a in t),ys=x['ys']))
    return data
def agg(rows,suffix):
    return {k+suffix:round(st.median(r[k] for r in rows),4) for k in ['tokens','tps','ttft','tpot']}
def diagnostic(m):
    by=defaultdict(list);offers=Counter();hits=Counter();batches={}
    def tag(k):return 'rng' if k.startswith('rng') else k.split('-')[0]
    for x in read(m):
        for k,d in x.get('offers',{}).items():offers[tag(k)]+=len(d)
        if 'hit' in x:hits[tag(x['key'])]+=x['hit']
        if 'rows' in x:by[tag(x['rows'][0]['key'])].append(x)
        if 'batch' in x:batches[x['batch']['tag']]=x['batch']
    assert x['final']['free']==255
    if m.startswith(('group','w8')):assert len(x['calls'])==16 and min(x['calls'].values())>0
    for k,L in by.items():
        rows=[r for l in L for r in l['rows']]
        steps=[l for l in L if any(r['draft'] for r in l['rows'])]
        plain=[l for l in L if all(r['scheduled']==1 for r in l['rows'])]
        a=[r['accepted'] for r in rows if r['draft']]
        n=sum(len(r['draft']) for r in rows)
        def avg(L,col):return round(st.mean(l[col] for l in L),5) if L else ''
        cost.append(dict(mode=m,work=k,offers=offers[k],verified=n,accepted=sum(a),accept_rate=round(sum(a)/n,5) if n else '',rounds=len(a),mean_accept=round(st.mean(a),4) if a else '',hist=dict(Counter(a)),rollback=n-sum(a),visible_accept=sum(min(len(r['out']),r['accepted']) for r in rows),emitted=sum(len(r['out']) for r in rows),hit=hits[k],verify_step_ms=avg(steps,'step_ms'),sample_ms=avg(steps,'sample_ms'),propose_ms=avg(steps,'propose_ms'),ordinary_ms=avg(plain,'step_ms')))
    return batches
def diff(u,v):return next((i for i,(a,b) in enumerate(zip(u,v)) if a!=b),None) if len(u)==len(v) else -1
cost=[];time=[];quality=[];greedy=[]
for base in ['native','group','w8','apc','mimo']:
    mode=base+('_mtp' if base=='mimo' else '_ng')
    if not (R/(mode+'.log')).exists() or 'PASS '+mode not in (R/(mode+'.log')).read_text():continue
    A,B=map(diagnostic,(base,mode))
    p,q=map(perf,(base,mode))
    for (k,b),L in p.items():
        H=q[k,b]
        assert len(L)==len(H)==3
        changes=[(i,key,diff(y,v['ys'][key])) for i,(u,v) in enumerate(zip(L,H)) for key,y in u['ys'].items() if y!=v['ys'][key]]
        time.append(dict(mode=mode,work=k,b=b,**agg(L,'0'),**agg(H,'1'),ratio=round(st.median(x['tps'] for x in H)/st.median(x['tps'] for x in L),4),mismatch=len(changes),first=changes[:1]))
    for k in A:
        if k.startswith('rng'):continue
        assert A[k]['ids']==B[k]['ids']
        for key,y in A[k]['ys'].items():
            if key=='cancel-0':continue
            z=B[k]['ys'][key]
            i=diff(y,z)
            greedy.append(dict(mode=mode,key=key,equal=i is None,pos=i,left=y[i] if i!=None else '',right=z[i] if i!=None else ''))
    u,v=[torch.load(R/(m+'.pt'),map_location='cpu',weights_only=True) for m in (base,mode)]
    for k,x in u.items():
        y=v[k]
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        for j,(a,b) in enumerate(zip(x,y,strict=True)):
            mx=(a-b).abs().max().item()
            rel=((a-b).norm()/a.norm()).item()
            cos=torch.cosine_similarity(a.double(),b.double(),0).item()
            quality.append(dict(mode=mode,fixture=k,pos=j,absmax=mx,relL2=rel,cos=cos,ok=mx<=.5 and rel<=.02 and cos>=.9998))
    g=[x for x in quality if x['mode']==mode]
    print(mode,'bad',sum(not x['ok'] for x in g),'max',max(x['absmax'] for x in g),'greedy',[(x['key'],x['pos']) for x in greedy if x['mode']==mode and not x['equal']],'perf',sum(x['mismatch'] for x in time if x['mode']==mode))
    if base=='native':
        stats=[]
        for i in range(5):
            a,b=[Counter(y[i] for k,d in z.items() if k.startswith('rng') for y in d['ys'].values()) for z in (A,B)]
            n=a.total()
            assert n==b.total()==512
            keys=[k for k,_ in (a+b).most_common(6)]
            stats.append(dict(pos=i,n=n,counts={k:[a[k],b[k]] for k in keys},other=[n-sum(z[k] for k in keys) for z in (a,b)],TV=sum(abs(a[k]-b[k]) for k in a|b)/(2*n)))
        json.dump(stats,open('random.json','w'),indent=2)
for name,rows in [('timing',time),('cost',cost),('logits',quality),('greedy',greedy)]:csvout(name,rows)
