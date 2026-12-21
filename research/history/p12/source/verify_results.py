"""Offline checks for saved evidence. Standard library only."""
from pathlib import Path
from collections import Counter
import json,csv,hashlib,statistics as st
raw=Path('raw')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(open(p)))
def lines(p):return list(map(json.loads,open(p)))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert digest('limits.json')==Path('limits.sha256').read_text().split()[0]
assert read('raw/audit.json')['revision']==read('p12_contract.json')['model']
assert read('raw/audit.json')['sha256']==read('lock.json')['sha256']
logs=Path('raw/faults.log').read_text()
assert 'timeout exit=1 ' in logs and 'crash exit=1 ' in logs
assert 'Watchdog caught collective operation timeout' in Path('raw/fault_timeout.log').read_text()
assert 'exitcode: 42' in Path('raw/fault_crash.log').read_text()
for r in (0,1):
    a=lines(raw/f'streams{r}.jsonl')
    assert len(a)==60 and len(set(x['stream'] for x in a))==2
    assert all(i==x['seq'] and x['error']['pass'] for i,x in enumerate(a))
    print('stream rank',r,'max relative L2',max(x['error']['relative_l2'] for x in a))
modes=['native','owner','reuse','merged','native_qk']
for mode in modes:
    d=raw/mode
    per_layer=3 if mode in ['merged','native_qk'] else 4
    ranks=[]
    for r in (0,1):
        a=rows(d/f'collectives{r}.csv')
        l=rows(d/f'layers{r}.csv')
        assert len(l)==64 and len(a)==4*(16*per_layer+2)
        assert all(x['group']=='tp' and int(x['counts_network_bytes'])==0 for x in a)
        assert sum(int(x['bytes']) for x in a)==4215296
        ranks.append([(x['api'],x['step'],x['layer'],x['bytes']) for x in a])
        assert all(int(x['api'])==per_layer and int(x['bytes'])==12288*int(x['t']) for x in l)
        assert [int(x['step']) for x in l]==[i//16 for i in range(64)]
        assert [int(x['layer']) for x in l]==[i%16 for i in range(64)]
        if mode!='native':
            assert all(x['error']['pass'] for x in read(d/'diff.json'))
    assert ranks[0]==ranks[1]
    assert read(d/'tokens.json')==read(raw/'native/tokens.json')
    print(mode,len(a),'API/rank',sum(int(x['kernel_count']) for x in a),'NCCL/rank')
service=rows('service.csv')
assert len(service)==10 and sum(int(x['n']) for x in service)==480
assert all(x['errors']=='0' and x['different']=='[]' for x in service)
trajectory=rows('trajectory.csv')
assert len(trajectory)==320 and all(x['pass']==x['same']=='True' for x in trajectory)
print('trajectory max abs',max(float(x['max_abs']) for x in trajectory))
assert len(rows('critical_steps.csv'))==960
for c in (1,8):
    s={x['mode']:float(x['throughput']) for x in service if int(x['c'])==c}
    for x,y in [('owner','native'),('reuse','owner'),('merged','reuse'),('native_qk','native'),('merged','native')]:
        print(c,x,'vs',y,'%.2f%%'%(100*(s[x]/s[y]-1)))
print('PASS')
