from pathlib import Path
from collections import defaultdict,Counter
import csv,json
R=Path('raw')
def index(f):
    out=defaultdict(lambda:defaultdict(list))
    for x in map(json.loads,open(R/f)):
        out[x['key']][x.get('event',x.get('state'))].append(x)
    return out
p,d,g=map(index,('P.jsonl','D.jsonl','gateway.jsonl'))
rows=[]
for m in ['pd','pdp','pdchunk','pdcache','pdcombo']:
    if not (R/(m+'.requests')).exists():continue
    client=list(map(json.loads,open(R/(m+'.requests'))))
    obs=list(map(json.loads,open(R/(m+'-D.jsonl'))))
    for q in client:
        name=q['name']
        if name=='over':continue
        k=q['key']
        pp,dd,gw=p[k],d[k],g[k]
        if not gw['decoding']:
            raise AssertionError(('missing decode',m,name))
        x=gw['decoding'][0]
        L=len(q['prompt'])
        nread=(x['remote']+15)//16
        done=dd['DONE']
        recv=dd['receive'][0]
        src=pp['finish'][0]['blocks']
        charges=[e['n'] for e in dd['scheduled']]
        freed=[e for e in obs if e['event']=='free' and e['key']==k]
        preempt=sum(e['status']=='RUNNING' for e in freed)
        if not nread:
            assert not done and not recv['local'] and x['backend']=='local_APC'
        else:
            assert len(done)==len(dd['submit'])==1 and done[0]['backend']=='UCX'
            assert done[0]['descriptors']==nread*32 and done[0]['bytes']==x['bytes']==nread*2097152
            assert done[0]['t']<=dd['scheduled'][0]['t']
        assert x['remote']+x['local']==L and x['local']%16==0
        assert len(recv['local'])==nread and recv['remote']==src
        assert len(pp['release'])==len(pp['notification'])==1
        assert pp['notification'][0]['t']<=pp['release'][0]['t']
        assert charges[0]==1 and q['ok']
        assert len(gw['cancelled' if name=='cancel' else 'completed'])==1
        assert freed[-1]['status']==('FINISHED_ABORTED' if name=='cancel' else 'FINISHED_LENGTH_CAPPED')
        delta=sum(charges)-(q['n']-1)
        if name=='cancel':status='cancelled'
        elif preempt:status='preempted'
        elif not nread:status='local_only'
        else:status='reuse'
        if status in ['reuse','local_only']:assert delta==0
        rows.append(dict(mode=m,name=name,key=k,result=status,local=x['local'],remote=x['remote'],
                         bytes=x['bytes'],us=x.get('elapsed_us'),preemptions=preempt,D_tokens=sum(charges),
                         extra=delta if name!='cancel' else None))
    print(m,Counter(x['result'] for x in rows if x['mode']==m))
with open('pd_transfers.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
