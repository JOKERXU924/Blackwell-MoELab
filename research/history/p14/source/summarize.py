"""Offline analysis of v0.11.0 traces. No GPU required."""
from pathlib import Path
import csv,json,statistics as st
from collections import defaultdict,Counter
R=Path('raw')
def read(f):
    return [json.loads(s) for s in f.read_text().splitlines() if s] if f.exists() else []
def write(f,data):
    if not data:return
    with open(f+'.csv','w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def stats(items):
    return round(st.median(items),3) if items else None
def by(tag,rows):
    return [v for k,v in rows.items() if k.startswith(tag)]
cases=['base','c32','c128','apc','plugin','async','combo','comboasync','epnative','ep','pd','pdp','pdchunk','pdcache','pdcombo','ref','small','medium','cache128','cacheasync','roomnative','room']
trace={}
requests={}
details=[]
features=[]
times=[]
diffs=[]
gateway={x['key']:x for x in read(R/'gateway.jsonl') if x['state']=='decoding'}
for m in cases:
    rows={x['name']:x for x in read(R/(m+'.requests'))}
    if len(rows)<41:continue
    requests[m]=rows
    pd=m.startswith('pd')
    for role in (['P','D'] if pd else ['P']):
        data=read(R/(m+'-'+role+'.jsonl'))
        cfg=next(x for x in data if x['event']=='config')
        steps=[x for x in data if x['event']=='step']
        checks=[x for x in data if 'valid' in x]
        hits=defaultdict(list)
        frees=defaultdict(list)
        compute=defaultdict(list)
        scores=defaultdict(list)
        calls=defaultdict(list)
        for x in data:
            if x['event']=='hit':hits[x['key']].append(x['hit'])
            if x['event']=='free':frees[x['key']].append(x['status'])
            if x['event']=='expert' and x['t']>=cfg['t']:calls[(x['rank'],x['layer'])].append(x['calls'])
            if x['event']=='step':
                for k,v in x['tokens'].items():compute[k].append((v,x['computed'][k]))
            if x['event']=='sample':
                for k,ids,vs in zip(x['keys'],x['ids'],x['values']):
                    if k and (not scores[k] or scores[k][0][0]==x['pid']):
                        scores[k].append((x['pid'],ids,vs))
        trace[m,role]={}
        for name,row in rows.items():
            k=row['key']
            if not k:continue
            length=len(row['prompt'])+int(role=='D')
            sched=compute[k]
            seq=[n for n,c in sched]
            h=hits[k][0] if hits[k] else 0
            g=gateway.get(k,{}) if role=='D' else {}
            expected=length-h+(0 if pd and role=='P' else row['n']-1-int(role=='D'))-g.get('remote',0)
            accounting=(sum(seq)-expected if name!='cancel' and row['ok'] else None)
            samples=scores[k]
            valid=[(ids,vs) for (n,c),(_,ids,vs) in zip(sched,samples) if c>=length]
            trace[m,role][name]=valid
            details.append(dict(mode=m,role=role,name=name,key=k,prompt=length,first_hit=h,hits=hits[k],
                remote=g.get('remote',0),bytes=g.get('bytes',0),scheduled=sum(seq),steps=seq,delta=accounting,
                frees=frees[k],sample_rows=len(samples),schedule_rows=len(sched),ok=row['ok']))
        selected=[x for x in details if x['mode']==m and x['role']==role]
        def median_for(group,f):
            return stats([x[f] for x in selected if x['name'].startswith(group)])
        features.append(dict(mode=m,role=role,cls=cfg['cls'],async_on=cfg['async_on'],chunk=cfg['chunk'],apc=cfg['apc'],
            blocks=cfg['blocks'],budget=cfg['budget'],max_tokens=max(x['total'] for x in steps),
            budget_violations=sum(sum(x['tokens'].values())!=x['total'] or x['total']>cfg['budget'] for x in steps),
            checks=len(checks),invalid_refs=sum(not x['valid'] for x in checks),min_free=min(x['free'] for x in checks),
            peak_ref=max(max(x['refs'].values(),default=0) for x in checks),
            final_free=checks[-1]['free'],final_active=len(checks[-1]['status']),
            mixed_steps=sum(len(x['tokens'])>1 and max(x['tokens'].values())>1 and min(x['tokens'].values())==1 for x in steps),
            preemptions=sum(x['status']=='RUNNING' for x in data if x['event']=='free'),
            aborted=sum(x['status']=='FINISHED_ABORTED' for x in data if x['event']=='free'),
            cold=median_for('cold','first_hit'),hot=median_for('hot','first_hit'),
            shared=median_for('shared','first_hit'),private=median_for('private','first_hit'),
            cold_tokens=median_for('cold','scheduled'),hot_tokens=median_for('hot','scheduled'),
            shared_tokens=median_for('shared','scheduled'),private_tokens=median_for('private','scheduled'),
            ahead=sum(x['delta']==1 for x in selected if cfg['async_on']),
            unexpected=[x['name'] for x in selected if x['delta'] and not (cfg['async_on'] and x['delta']==1) and 'RUNNING' not in x['frees']],
            errors=[k for k,x in rows.items() if not x['ok']],
            plugin_calls={str(k):len(v) for k,v in calls.items()},
            stagnant=sum(b!=a+1 for v in calls.values() for a,b in zip(v,v[1:])),
            no_release=[x['name'] for x in selected if not x['frees']]))
    for group in ['cold','hot','shared','private','mix','pressure']:
        a=by(group,rows)
        t=[x['times'][0] for x in a if x['times']]
        times.append(dict(mode=m,group=group,n=len(a),errors=sum(not x['ok'] for x in a),
            ttft_ms=stats(t),e2e_ms=stats([x['ms'] for x in a]),
            ttft_raw=[round(v,3) for v in t]))

def logit(m,name,j):
    role='D' if m.startswith('pd') and j>0 else 'P'
    index=j-int(role=='D')
    vals=trace[m,role].get(name,[])
    if index>=len(vals):return None
    ids,vs=vals[index]
    return dict(ids=ids,values=vs,gap=vs[0]-vs[1],matches=(requests[m][name]['ids'][j] in
        ([ids[0]] if vs[0]>vs[1] else ids)))
pairs={'room':'roomnative','roomnative':'cache128','plugin':'ref','apc':'ref','combo':'cache128','comboasync':'cacheasync','ep':'epnative',
       'pdp':'pd','pdcache':'pdchunk','pdcombo':'pdcache','pd':'ref','pdchunk':'medium',
       'small':'ref','medium':'ref','async':'medium','cacheasync':'cache128','cache128':'medium',
       'base':'ref','c32':'small','c128':'medium','epnative':'cache128'}
for mode,base in pairs.items():
    if base not in requests or mode not in requests:continue
    for name,x in requests[mode].items():
        if name not in requests[base]:continue
        y=requests[base][name]
        if not (x['ok'] and y['ok']):continue
        assert x['prompt']==y['prompt']
        if x['ids']!=y['ids']:
            j=next(i for i,(a,b) in enumerate(zip(x['ids'],y['ids'])) if a!=b)
            diffs.append(dict(mode=mode,base=base,name=name,first=j+1,out=x['ids'][j],ref=y['ids'][j],
                    logits=logit(mode,name,j),ref_logits=logit(base,name,j)))
write('invariants',features)
write('accounting',details)
write('ablation',times)
Path('divergences.json').write_text(json.dumps(diffs,indent=2))
for x in features:
    print(*(x[k] for k in ['mode','role','cls','budget','checks','invalid_refs','final_free','peak_ref','preemptions','aborted','hot','hot_tokens','unexpected','errors','no_release','plugin_calls']))
print('diff',Counter(x['mode'] for x in diffs))
