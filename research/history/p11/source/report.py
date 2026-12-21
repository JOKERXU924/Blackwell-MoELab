import statistics as st,csv,json
from pathlib import Path
from collections import defaultdict
raw=Path('raw')
def load(name):return json.loads((raw/name).read_text())
limits=json.load(open('limits.json'))
def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
stages=[]
counts=[]
for row in map(json.loads,open(raw/'stages.jsonl')):
    assert sum(row['counts'])==row['t']*row['k']
    for key,res in row['errors'].items():
        assert res['pass']
        stages.append(dict(case=row['case'],stage=key,**res))
    for i,n in enumerate(row['counts']): counts.append(dict(case=row['case'],expert=i,branches=n))
assert len(set(x['case'] for x in stages))==14
save('stages',stages)
save('experts',counts)
samples=defaultdict(list)
for row in map(json.loads,open(raw/'layer_time.jsonl')):
    if row['round']>=0:
        for k in ('event','wall'):samples['layer_'+k,row['t'],row['fn']].append(row[k])
logits=[]
profile={}
for mode,num in [('native',0),('one',1),('all',16)]:
    kernels=load(mode+'_kernels.json')
    profile[mode]={k:sum(v for n,v in kernels.items() if k in n) for k in ['_branch_gemm','fused_moe_kernel']}
    assert profile[mode]['_branch_gemm']==num*2*8 and profile[mode]['fused_moe_kernel']==(16-num)*2*8,profile
    for row in load(mode+'_time.json'):
        assert row['ids']==load('native.json')['outputs'][{17:1,128:3}[row['prompt']]]
        if row['round']>=0:samples['engine_wall',row['prompt'],mode].append(row['ms'])
    if mode!='native':
        d=load(mode+'_diff.json')
        assert not d['first'] and len(d['steps'])==32
        for x in d['steps']:
            assert x['metrics']['pass'] and x['same']
            logits.append(dict(mode=mode,t=x['length'],step=x['step'],**x['metrics'],
                native_id=x['native']['ids'][0],ours_id=x['custom']['ids'][0],
                native_gap=x['native']['gap'],ours_gap=x['custom']['gap']))
print(profile)
save('logits',logits)
assert len(samples)==22
stats=[]
for (scope,n,mode),values in sorted(samples.items()):
    assert len(values)==limits['repeats']
    median=st.median(values)
    stats.append(dict(scope=scope,t=n,mode=mode,n=len(values),median_ms=median,
        p95_ms=st.quantiles(values,n=100,method='inclusive')[94],
        native_over_candidate=st.median(samples[scope,n,'native'])/median))
    print(scope,n,mode,round(median,4),round(stats[-1]['native_over_candidate'],3))
save('times',stats)
print('PASS')
