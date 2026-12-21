import json,csv,sys,statistics as st
from collections import Counter
from pathlib import Path
def save(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def read(p):return json.loads(p.read_text())
for mode in sys.argv[1:] or ['native','owner','reuse','merged','native_qk']:
    d=Path('raw',mode)
    traces=[]
    for rank in (0,1):
        e=read(d/f'kineto{rank}.json')['traceEvents']
        t=read(d/f'trace{rank}.json')
        calls=t['calls']
        anno={int(a['name'][2:]):a for a in e if a.get('cat')=='user_annotation' and a['name'].startswith('C/')}
        rt=[j for j in e if j.get('cat') in ('cuda_runtime','cuda_driver') and 'dur' in j]
        kernels=[j for j in e if j.get('cat')=='kernel']
        nccl=[k for k in kernels if 'nccl' in k['name'].lower()]
        sync=[]
        linked=[]
        for a in calls:
            c=anno[a['seq']]
            ins=[j for j in rt if c['ts']<=j['ts']<c['ts']+c['dur'] and c['tid']==j['tid']]
            corr={j['args'].get('correlation') for j in ins}
            ks=[k for k in nccl if k['args']['correlation'] in corr]
            assert ks and all(a['api'].replace('_','').lower() in k['name'].lower() for k in ks)
            linked.extend(k['args']['correlation'] for k in ks)
            a.update(kernel_count=len(ks),kernel_us=sum(k['dur'] for k in ks),
                collective_kernels=[k['name'] for k in ks],gpu_streams=[k['args']['stream'] for k in ks],
                correlation=[k['args']['correlation'] for k in ks],ts_us=c['ts'],
                wait_events=sum('StreamWaitEvent' in j['name'] for j in ins),
                sync=[j['name'] for j in ins if 'Synchronize' in j['name']],counts_network_bytes=0)
        assert Counter(linked)==Counter(k['args']['correlation'] for k in nccl)
        for j in rt:
            if 'Synchronize' in j['name']:
                prior=[a for a in calls if a['ts_us']<=j['ts']]
                sync.append(dict(name=j['name'],ts=j['ts'],us=j['dur'],after_seq=prior[-1]['seq'] if prior else -1,step=prior[-1]['step'] if prior else -1))
        save(d/f'sync{rank}.csv',sync)
        save(d/f'collectives{rank}.csv',calls)
        custom=sum('_branch_gemm' in j['name'] for j in kernels)
        expected=128 if mode in ['owner','reuse','merged'] else 0
        assert custom==expected,(mode,rank,custom)
        assert len(t['layers'])==64 and all(sum(x['counts'])==8*x['t'] for x in t['layers'])
        for row in t['layers']:
            cs=[a for a in calls if (a['layer'],a['step'])==(row['layer'],row['step'])]
            assert sum(a['part']=='moe' for a in cs)==1
            row.update(api=len(cs),bytes=sum(a['bytes'] for a in cs),nccl=sum(a['kernel_count'] for a in cs),
               nccl_us=sum(a['kernel_us'] for a in cs),cpu_sync=sum(len(a['sync']) for a in cs))
        save(d/f'layers{rank}.csv',t['layers'])
        traces.append(t)
        print(mode,rank,'calls,kernels,bytes',len(calls),len(nccl),sum(a['bytes'] for a in calls),'custom',custom,'alloc',t.get('allocations'))
    assert [[(x['step'],x['layer'],x['group'],x['api'],x['shape']) for x in t['calls']] for t in traces][0]==[(x['step'],x['layer'],x['group'],x['api'],x['shape']) for x in traces[1]['calls']]
    cp=[]
    for a,b in zip(*(t['layers'] for t in traces)):
        assert a['counts']==b['counts'] and a['local']+b['local']==8*a['t']
        cp.append(dict(step=a['step'],layer=a['layer'],layer_max_us=max(a['layer_us'],b['layer_us']),moe_max_us=max(a['moe_us'],b['moe_us'])))
    save(d/'critical_trace.csv',cp)
