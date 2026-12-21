import csv,json,statistics as st,re,sys
from pathlib import Path
def dist(vals):
    v=sorted(vals)
    def pct(q):
        k=(len(v)-1)*q
        i=int(k)
        return round(v[i]+(k-i)*(v[min(i+1,len(v)-1)]-v[i]),4)
    return dict(n=len(v),p50=pct(.5),p95=pct(.95),p99=pct(.99))
root=Path('raw')
rows=[]
def read(p):return json.loads(p.read_text())
for mode in sys.argv[1:] or 'qsingle qtp2 qreplica single tp2 replica ep2'.split():
    d=root/mode
    prompt=read(Path('qwen.json' if mode.startswith('q') else 'olmoe.json'))
    data=list(map(json.loads,(d/'requests.jsonl').read_text().splitlines()))
    assert len(data)==112 and all(x['prompt']==prompt[x['i']] for x in data)
    gpu=list(csv.reader((d/'gpu.csv').open()))[1:]
    peak=[max(int(r[3]) for r in gpu if int(r[1])==j) for j in (0,1)]
    tp=2 if mode.endswith(('tp2','ep2')) else 1
    rep=2 if mode.endswith('replica') else 1
    capacity=[]
    for j in range(rep):
        s=(d/f'server{j}.log').read_text()
        for rank in range(tp):assert f'rank {rank} in world size {tp} is assigned' in s
        assert 'Using Flash Attention backend' in s
        capacity.append(int(re.search('GPU KV cache size: ([0-9,]+)',s)[1].replace(',','')))
    for c in [1,8]:
        subset=[x for x in data if x['c']==c and x['round']]
        speeds=[]
        for rnd in (1,2,3):
            z=[x for x in subset if x['round']==rnd]
            assert sorted(x['i'] for x in z)==list(range(16))
            assert all(x['replica']==x['i']%rep for x in z)
            span=max(x['end'] for x in z)-min(x['start'] for x in z)
            speeds.append(round(sum(len(x['ids']) for x in z if not x['error'])*1e9/span,3))
        ok=[x for x in subset if not x['error']]
        assert all(x['actual']==x['prompt'] and len(x['prompt'])==128 and len(x['times'])==len(x['ids'])==32
                   and x['start']<x['times'][0]<x['times'][-1]<=x['end'] and x['done'] for x in ok)
        gaps=[(b-a)/1e6 for x in ok for a,b in zip(x['times'],x['times'][1:])]
        assert min(gaps)>=0
        row=dict(mode=mode,c=c,n=len(subset),errors=len(subset)-len(ok),error_rate=1-len(ok)/len(subset),
            ttft_ms=dist([(x['times'][0]-x['start'])/1e6 for x in ok]),
            tpot_ms=dist([(x['times'][-1]-x['times'][0])/31e6 for x in ok]),itl_ms=dist(gaps),
            e2e_ms=dist([(x['end']-x['start'])/1e6 for x in ok]),throughput=speeds,
            median_tok_s=st.median(speeds),cv_pct=round(st.stdev(speeds)*100/st.mean(speeds),2),peak_MiB=peak,kv_tokens=capacity)
        rows.append(row)
        print(mode,c,row['errors'],row['ttft_ms']['p50'],row['tpot_ms']['p50'],speeds,row['cv_pct'],peak,capacity)
Path('metrics.json').write_text(json.dumps(rows,indent=2))
with open('summary.csv','w') as f:
    flat=[{**{k:v for k,v in r.items() if not isinstance(v,dict)},**{k+'_'+q:n for k,v in r.items() if isinstance(v,dict) for q,n in v.items()}} for r in rows]
    w=csv.DictWriter(f,fieldnames=flat[0])
    w.writeheader()
    w.writerows(flat)
assert not any(r['errors'] for r in rows)
