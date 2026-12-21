import json,csv,torch,statistics as st
from pathlib import Path
from metrics import measure
modes=['native','owner','reuse','merged','native_qk']
D=Path('raw')
def load(k):return json.load(open(D/k))
def save(k,rows):
    with open(k+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def top(y):
    v,i=y.float().topk(2)
    return i.tolist(),float(v[0]-v[1])
traj=load('trajectory.json')
rows=[]
for r in range(2):
    logits=torch.load(D/f'trajectory{r}.pt',weights_only=True).view(4,5,8,50304)
    for i,c in enumerate(traj):
        for m,mode in enumerate(modes):
            for j,token in enumerate(c['ids']):
                a,b=logits[i,0,j],logits[i,m,j]
                assert a.argmax().item()==token
                ids,gap=top(a)
                cand,delta=top(b)
                rows.append(dict(rank=r,mode=mode,prompt=len(c['prompt']),step=j,native=ids,ours=cand,
                            native_margin=gap,candidate_margin=delta,same=token==b.argmax().item(),**measure(b,a,'logits')))
save('trajectory',rows)
bad=[x for x in rows if not x['pass'] or not x['same']]
print('max abs',max(x['max_abs'] for x in rows),'first mismatch',bad[:1])
assert not bad
events=[load(f'events{r}.json') for r in (0,1)]
requests=[x for x in load('critical_requests.json') if x['round']>=0]
assert len(events[0])==len(events[1])==len(requests)*8==960
steps=[]
for i,x in enumerate(requests):
    assert x['ids']==next(c['ids'] for c in traj if len(c['prompt'])==x['n'])
    for j in range(8):
        a,b=(ev[8*i+j] for ev in events)
        assert a['mode']==b['mode']==x['mode']
        steps.append(dict(mode=x['mode'],round=x['round'],n=x['n'],step=j,r0=a['ms'],r1=b['ms'],max_ms=max(a['ms'],b['ms'])))
save('critical_steps',steps)
summary=[]
for n in (17,128):
    for m in modes:
        for stage in ('prefill','decode','generate'):
            if stage=='generate':data=[x['wall_ms'] for x in requests if x['mode']==m and x['n']==n]
            else:data=[x['max_ms'] for x in steps if x['mode']==m and x['n']==n and (x['step']==0)==(stage=='prefill')]
            summary.append(dict(prompt=n,mode=m,stage=stage,count=len(data),p50=st.median(data),p95=st.quantiles(data,n=100,method='inclusive')[94]))
save('critical',summary)
print('PASS')
