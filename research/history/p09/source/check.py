from pathlib import Path
import json
def load(name):return json.loads(Path('raw',name).read_text())
api=list(map(json.loads,open('raw/api.jsonl')))
answers=[r for r in api if 'response' in r]
assert [r['status'] for r in answers]==[200,200,200,400,400,404]
native=load('native_one.json')
resp=answers[1]['response']['choices'][0]
assert native['ids']==resp['token_ids'] and native['prompt_ids']==resp['prompt_token_ids']
streamed=[]
for r in api:
    if r.get('data')=='data: [DONE]':break
    if 'data' in r:streamed.extend(json.loads(r['data'][6:])['choices'][0].get('token_ids') or [])
assert len(streamed)==16 and streamed==answers[0]['response']['choices'][0]['token_ids']
assert api[-1]['abort'] and api[-1]['health']==200 and not any(api[-1]['queue'])
assert load('kernels.json')['fused_moe_kernel']>0
assert 'PASS UCX' in Path('raw/nixl_test.log').read_text()
def samples(mode):
    a=list(map(json.loads,open(f'raw/{mode}/requests.jsonl')))
    return {(x['c'],x['round'],x['i']):x['ids'] for x in a if x['round']}
for p in ['q','']:
    ref=samples(p+'single')
    for mode in (['tp2','replica'] if p else ['tp2','replica','ep2']):
        other=samples(p+mode)
        assert len(ref)==len(other)==96 and ref.keys()==other.keys()
        print(p+mode,'matching greedy sequences',sum(ref[k]==other[k] for k in ref),'/96')
a=load('probe_ep2.json')
assert len(a['ranks'])==2
for i,r in enumerate(a['ranks']):
    e=r['moe']
    assert r['rank']==i==e['rank'] and r['world']==e['ep_size']==2
    assert e['local']==32 and e['dtype']=='torch.bfloat16' and e['k']==8 and not e['renorm']
    assert [j for j,k in enumerate(e['placement']) if k>=0]==list(range(32*i,32*i+32))
assert a['output']==load('probe_single.json')['output']
print('PASS')
s=Path('raw/ep2/server0.log').read_text()
for i in (0,1):
    line=next(t for t in s.splitlines() if f'[EP Rank {i}/2]' in t and '32/64' in t)
    assert all(f'{j}->{32*i+j}' in line for j in range(32))
print('EP service map PASS')
