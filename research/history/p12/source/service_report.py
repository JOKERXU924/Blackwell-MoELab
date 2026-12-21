import csv,sys,json,re,statistics as st
from pathlib import Path
def read(p):return json.loads(p.read_text())
def save(k,rows):
    with open(k+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pct(v):
    return round(st.quantiles(v,n=100,method='inclusive')[94],4)
allrows=[]
trace=[]
modes=['native','merged','reuse','owner','native_qk']
contract=read(Path('p12_contract.json'))
prompts=read(Path('inputs.json'))
ref={}
for m in sys.argv[1:] or modes:
    d=Path('raw')/m
    data=list(map(json.loads,(d/'requests.jsonl').read_text().splitlines()))
    assert len(data)==112
    argv=read(d/'launch0.json')['argv']
    assert argv[:len(contract['launch']['argv'])]==contract['launch']['argv']
    assert len(argv)==len(contract['launch']['argv'])+(0 if m=='native' else 2)
    log=(d/'server0.log').read_text()
    for rank in (0,1):
        assert f'rank {rank} in world size 2 is assigned as DP rank 0, PP rank 0, TP rank {rank}, EP rank {rank}' in log
        assert f'[EP Rank {rank}/2]' in log
        if m in ('owner','reuse','merged'):assert f'P12 executed {m} {rank} 4' in log
        g=read(d/f'groups{rank}.json')
        assert g['groups']['ep']['members']==g['groups']['tp']['members']==[0,1]
        calls=list(csv.DictReader((d/f'collectives{rank}.csv').open()))
        for i in range(4):
            s=[x for x in calls if int(x['step'])==i]
            for scope in ['whole','attention','moe']:
                a=s if scope=='whole' else [x for x in s if x['part']==('attn' if scope=='attention' else 'moe')]
                trace.append(dict(mode=m,rank=rank,step=i,scope=scope,calls=len(a),
                    all_reduce=sum(x['api']=='all_reduce' for x in a),all_gather=sum(x['api']=='all_gather' for x in a),
                    kernels=sum(int(x['kernel_count']) for x in a),payload=sum(int(x['bytes']) for x in a),
                    stream_waits=sum(int(x['wait_events']) for x in a),counts_bytes=0,
                    kernel_sum_us=sum(float(x['kernel_us']) for x in a)))
    mem=list(csv.reader((d/'gpu.csv').open()))[1:]
    peak=[]
    for rank in (0,1):
        samples=[x for x in mem if int(x[1])==rank]
        assert all(x[2].strip()==contract['ranks'][rank]['gpu_uuid'] for x in samples)
        peak.append(max(int(x[3]) for x in samples))
    kv=int(re.search('GPU KV cache size: ([0-9,]+)',log)[1].replace(',',''))
    for c in (1,8):
        rows=[x for x in data if x['round'] and x['c']==c]
        assert len(rows)==48
        speeds=[]
        different=[]
        for x in rows:
            assert not x['error'] and x['actual']==prompts[x['i']] and len(x['ids'])==32
            key=c,x['round'],x['i']
            if m=='native':ref[key]=x['ids']
            elif x['ids']!=ref[key]:different.append([x['round'],x['i'],next(i for i,(a,b) in enumerate(zip(x['ids'],ref[key])) if a!=b)])
        for j in range(1,4):
            rnd=[x for x in rows if x['round']==j]
            assert sorted(x['i'] for x in rnd)==list(range(16))
            speeds.append(512e9/(max(x['end'] for x in rnd)-min(x['start'] for x in rnd)))
        a=dict(mode=m,c=c,n=len(rows),errors=0,different=different,throughput=st.median(speeds),rounds=speeds,
               cv_pct=100*st.stdev(speeds)/st.mean(speeds),peak_MiB=peak,kv=kv)
        for label,t in [('ttft',[(x['times'][0]-x['start'])/1e6 for x in rows]),
                        ('tpot',[(x['times'][-1]-x['times'][0])/31e6 for x in rows]),
                        ('e2e',[(x['end']-x['start'])/1e6 for x in rows])]:
            a[label+'_p50']=st.median(t);a[label+'_p95']=pct(t)
        allrows.append(a)
        print(m,c,round(a['throughput'],2),round(a['cv_pct'],2),round(a['ttft_p50'],2),round(a['tpot_p50'],2),len(different),kv)
save('service',allrows)
save('communication',trace)
