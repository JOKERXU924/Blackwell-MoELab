"""Verify positive and negative evidence separately. Run after summarize and pd_audit."""
from pathlib import Path
from collections import Counter
import json,csv,ast,sys
R=Path('raw')
def read(f):return list(map(json.loads,(R/f).read_text().splitlines()))
strict='--partial' not in sys.argv
good='base c32 c128 apc plugin combo epnative ep pd pdp pdchunk pdcache pdcombo ref small medium cache128 roomnative room'.split()
failed='async asyncbare comboasync cacheasync asyncdebug'.split()
checks=list(csv.DictReader(open('invariants.csv')))
all_modes=set(x['mode'] for x in checks)
if strict:assert set(good)<=all_modes
for x in checks:
    m,r=x['mode'],x['role']
    if m not in good:continue
    assert x['errors']==x['no_release']==x['unexpected']=='[]',x
    assert int(x['final_active'])==int(x['invalid_refs'])==int(x['budget_violations'])==0,x
    assert int(x['final_free'])==int(x['blocks'])-1 and x['chunk']=='True'
    assert (x['async_on']=='True')==(x['cls']=='AsyncScheduler')==(m in ('room','roomnative'))
    assert int(x['aborted'])==int(not m.startswith('pd') or r=='D')
    enabled=x['apc']=='True'
    assert float(x['cold'])==float(x['private'])==0
    assert float(x['hot'])==256*enabled and float(x['shared'])==240*enabled
    assert int(x['peak_ref'])==(4 if enabled else 1)
    raw=read(m+'-'+r+'.jsonl')
    t=next(a['t'] for a in raw if a['event']=='config')
    steps=[a['total'] for a in raw if a['event']=='step' and a['total']]
    layers=0
    if m in ('plugin','combo','ep','pdp','pdcombo','room'):
        for rank in range(2 if m=='ep' else 1):
            for layer in (0,15):
                actual=[a['n'] for a in raw if a['event']=='expert' and a['t']>t and a['rank']==rank and a['layer']==layer]
                assert steps==actual,(m,r,rank,len(actual),len(steps))
                layers+=1
        assert int(x['stagnant'])==0
    q=read(m+'.requests')
    assert len(q)>=41 and all(z['ok'] for z in q)
    assert next(z for z in q if z['name']=='over')['status']==400
    assert next(z for z in q if z['name']=='limit')['status']==200
    for i in range(4):
        assert next(z['ids'] for z in q if z['name']=='cold'+str(i))==next(z['ids'] for z in q if z['name']=='hot'+str(i))
    print('PASS',m,r,'checks',x['checks'],'steps',len(steps),'scheduled',sum(steps),'layers_checked',layers)
for m in failed:
    if not strict and not (R/(m+'.requests')).exists():continue
    q=read(m+'.requests')
    errors=[x['name'] for x in q if not x['ok']]
    print('NEGATIVE',m,'failed cases',errors)
    assert errors and all(n.startswith('pressure') or n=='final' for n in errors)
if strict:
    for v in read('probes.jsonl'):
        if v['mode'] in ('small','medium') and v['ref']=='ref':
            print('CROSS_BUDGET',v['mode'],v['cache'],'within_limits',v['ok'])
        else:assert v['ok'],v
    for m,b in [('plugin','ref'),('ep','epnative'),('combo','cache128'),('pdcombo','pdcache'),('pdp','pd'),('room','roomnative')]:
        a,c=[{z['name']:z for z in read(i+'.requests')} for i in (m,b)]
        keys=a.keys() & c.keys()
        d=[k for k in keys if a[k]['ids']!=c[k]['ids']]
        print('MATCHED',m,b,len(keys)-len(d),'/',len(keys),'differences',sorted(d))
        assert not d,(m,b,d)
        assert all(a[k]['prompt']==c[k]['prompt'] for k in keys)
    assert len(list(csv.DictReader(open('pd_transfers.csv'))))>=200
    print('PASS internal invariants. See divergences.json for output differences.')
