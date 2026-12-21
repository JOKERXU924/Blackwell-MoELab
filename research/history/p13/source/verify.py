from pathlib import Path
import json
def rows(p):return list(map(json.loads,open('raw/'+p+'.jsonl')))
p,d,gw=map(rows,['P','D','gateway'])
def match(data,k,e):return [x for x in data if x['event']==e and x['key']==k]
def one(data,k,e):
 events=match(data,k,e)
 assert len(events)==1,(k,e)
 return events[0]
checks=rows('logits')
assert len(checks)==18 and all(x['ok'] for x in checks)
assert max(max(x['max_abs']) for x in checks)==0
assert all(not x['differences'] for x in rows('isolation')[1:])
cases=[x for x in rows('1p1d/requests') if x['round']]
assert len(cases)==96
for x in cases:
 k=x['id']+'-0'
 assert not x['error'] and x['actual']==x['prompt']
 r=one(d,k,'receive')
 done=one(d,k,'DONE')
 s=match(d,k,'scheduled')
 assert len(s)==31 and all(y['n']==1 for y in s) and s[0]['t']>=done['t']
 assert done['backend']=='UCX' and done['descriptors']==256 and done['bytes']==16777216
 assert one(p,k,'finish')['blocks']==r['remote'] and len(r['local'])==8
 assert one(p,k,'notification')['t']<=one(p,k,'release')['t']
 pos=one(d,k,'positions')
 assert pos['remote']==pos['next_position']==128 and pos['first']==x['ids'][0]
 assert [y['state'] for y in gw if y['key']==k]==['queued','prefilling','kv_ready','transferring','decoding','completed','drained']
assert rows('faults')[-1]['test']=='PASS'
assert 'renew' in [x['event'] for x in json.load(open('raw/delay.json'))['trace']]
assert any(any('waiting' in y and y.endswith(' 1.0') for y in x.get('stats',[])) for x in rows('queue_d'))
for port in (18751,18752):
 vals=Path('raw/'+str(port)+'.final').read_text().splitlines()
 assert len(vals)==3 and all(float(x.split()[-1])==0 for x in vals)
assert not list(Path('live').glob('*.grant'))
print('PASS: 96 validated transfers, 96 notifications/releases, 2976 D steps, 0 missing proof, 0 full recompute, 0 active grants')
