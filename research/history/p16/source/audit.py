import json, csv, collections, statistics
from pathlib import Path
r=Path('raw')
def read(path):return list(map(json.loads,open(path)))
def save(name,a):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,a[0])
        w.writeheader()
        w.writerows(a)
allrows=[];jitter=[]
for mode in ['native','native_ng','group','group_ng','w8','w8_ng','apc','apc_ng','mimo','mimo_mtp','row_ng','rowgroup_ng','roww8_ng','rowmimo_mtp']:
    z=read(r/(mode+'.jsonl'))
    assert z[-1]['final']['free']==255
    prev={};ends=0;stale=0;roll=0;peak=0;counts=collections.Counter();cut=0
    for x in z:
        if 'abort' in x:
            assert set(x['resources']['owners'])=={'cancel-1'}
        if 'offers' in x:prev.update(x['offers'])
        if 'rows' not in x:continue
        peak=max(peak,255-x['pre']['free'])
        for v in x['rows']:
            k=v['key']
            offer=prev.pop(k,[])
            d=v['draft']
            if d and not offer:stale+=len(d)
            if d and offer:assert d==offer[:len(d)]
            a=v['accepted']
            assert v['provisional']-v['computed']==v['rollback']==len(d)-a
            assert v['out']==v['raw'][:len(v['out'])]
            if d:
                assert v['raw'][:a]==d[:a]
                counts['full' if len(d)==a else 'partial' if a else 'reject']+=1
            cut+=len(v['raw'])-len(v['out'])
            roll+=v['rollback']
            if v['status'].startswith('FINISHED'):
                assert k not in x['post']['owners']
                ends+=1
    allrows.append(dict(mode=mode,finished=ends,max_blocks=peak,free=z[-1]['final']['free'],full=counts['full'],partial=counts['partial'],reject=counts['reject'],rollback=roll,no_fresh_offer=stale,trimmed=cut,peak_bytes=z[-1].get('peak','')))
    if not (r/(mode+'.perf')).exists():continue
    series=collections.defaultdict(list)
    for x in read(r/(mode+'.perf')):
        if x['j']==0:continue
        assert sum(len(a) for a in x['ys'].values())==sum(t[1] for times in x['times'].values() for t in times)
        series[x['tag'],x['b']].append(sum(len(a) for a in x['ys'].values())*1000/x['ms'])
    for (tag,b),samples in series.items():
        assert len(samples)==3
        jitter.append(dict(mode=mode,tag=tag,b=b,min=min(samples),median=statistics.median(samples),max=max(samples),cv=statistics.stdev(samples)/statistics.mean(samples)))
save('kv',allrows)
save('spread',jitter)
