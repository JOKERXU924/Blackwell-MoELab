import json,csv,statistics as st,math,sys
from pathlib import Path
R=Path('raw')
cfg=json.load(open('limits.json'))
def write(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(p):return json.loads((R/p).read_text())
def quantile(v,p):
    x=sorted(v)
    k=(len(x)-1)*p
    a=math.floor(k)
    return x[a]+(x[math.ceil(k)]-x[a])*(k-a)
memory=[];perf=[];quality=[];margins=[]
layers=list(map(json.loads,open(R/'layers.jsonl')))
assert len(layers)==64 and all(max(x['kernel_max'].values())==0 and sum(x['counts'])==x['n']*8 for x in layers)
write('layers',[{k:x[k] for k in ['group','layer','n','rel_l2','max_abs']}|dict(kernel_max=max(x['kernel_max'].values())) for x in layers])
base=read('m0.json')
for g in [0,64,16]:
    q=read(f'score{g}.json')
    assert q['summary']['nonfinite']==0 and q['summary']['targets']==846
    quality.append(dict(**q['summary'],joint_replacement=sum(x['joint_replacement'] for x in q['greedy']),
        run8=sum(x['run8'] for x in q['greedy']),empty=sum(x['empty'] for x in q['greedy']),invalid=sum(x['invalid'] for x in q['greedy'])))
    if g and (R/f'q{g}/top2.json').exists():
        a,b=read('q0/top2.json'),read(f'q{g}/top2.json')
        for row in q['greedy']:
            if row['first'] is None:continue
            j,i=row['first']-1,row['doc']
            margins.append(dict(group=g,doc=i,step=j+1,chosen_base=read('q0/greedy.json')[i]['tokens'][j],chosen_quant=read(f'q{g}/greedy.json')[i]['tokens'][j],base_ids=a[i]['ids'][j],quant_ids=b[i]['ids'][j],
                base_gap=a[i]['gap'][j],quant_gap=b[i]['gap'][j]))
    x=read(f'm{g}.json')
    z=x['inventory']
    assert z['kv']==167772160 and z['unquantized']==base['inventory']['unquantized']==953421824
    assert z['expert']==6442450944*(1 if g else 2) and z['scale']==(6442450944//g*4 if g else 0)
    assert len(x['delta_calls'])==16 and set(x['delta_calls'].values())=={224}
    nv=[int(r[2]) for r in list(csv.reader(open(R/f'process{g}.csv')))[1:] if len(r)==3 and int(r[1])==x['pid']]
    assert nv
    a=x['resident']['allocated']
    memory.append(dict(group=g,pid=x['pid'],**z,other_allocated=a-sum(z.values()),resident=a,
        expert_saving=1-(z['expert']+z['scale'])/base['inventory']['expert'],resident_saving=1-a/base['resident']['allocated'],
        workspace32=x['32']['workspace_upper'],workspace256=x['256']['workspace_upper'],
        runtime_peak=max(x[k]['peak_allocated'] for k in ['32','256']),
        observed_torch_peak=max(x[k]['peak_allocated'] for k in ['loaded','resident','32','256']),
        observed_reserved_peak=max(x[k]['peak_reserved'] for k in ['loaded','resident','32','256']),
        process_peak_MiB=max(nv),process_samples=len(nv),process_saving=1-max(nv)/memory[0]['process_peak_MiB'] if g else 0))
    for n in cfg['lengths']:
        r=[a for a in x['rows'] if a['n']==n]
        ref=[a for a in base['rows'] if a['n']==n]
        assert len(r)==len(ref)==cfg['repeats'] and all(y['prompt']==b['prompt'] and len(y['tokens'])==16 for y,b in zip(r,ref))
        for kind in ('prefill_ms','decode_ms','e2e_ms'):
            v=[y[kind] for y in r]
            perf.append(dict(group=g,n=n,measure=kind,samples=len(v),median=st.median(v),p95=quantile(v,.95),
               ratio_base_over_this=st.median(y[kind] for y in ref)/st.median(v),
               different=sum(y['tokens']!=b['tokens'] for y,b in zip(r,ref))))
assert len(set(x['pid'] for x in memory))==3
write('memory',memory);write('quality',quality);write('timing',perf)
if margins:write('divergences',margins)
print('validated',len(margins),'divergences recorded')
