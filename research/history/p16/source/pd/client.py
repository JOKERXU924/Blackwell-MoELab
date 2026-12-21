import sys,json,time,statistics,httpx
from pathlib import Path
mode=sys.argv[1]
c=httpx.Client(timeout=90,trust_env=False)
url='http://127.0.0.1:1875'
for i in range(180):
    try:
        if all(c.get(url+p+'/health').status_code==200 for p in '12'):break
    except httpx.TransportError:pass
    time.sleep(1)
else:raise RuntimeError('server not ready')
def snap(i):
    data=c.get(url+'2/metrics').text
    Path('raw/'+mode+'.'+str(i)+'.metrics').write_text('\n'.join(x for x in data.splitlines() if x.startswith('vllm:spec') or x.startswith('vllm:kv_cache_usage')))
def req(x,stream):
    body=dict(model='olmoe',prompt=x['ids'],max_tokens=x['n'],ignore_eos=True,temperature=0,return_token_ids=True,stream=stream)
    ids=[];t=[]
    start=time.perf_counter()
    with c.stream('POST',url+'0/v1/completions',json=body) as resp:
        if resp.status_code!=200:raise RuntimeError(resp.read()[:512])
        for line in resp.iter_lines():
            if not line or line=='data: [DONE]':continue
            data=json.loads(line.removeprefix('data: '))
            if 'error' in data:raise RuntimeError(data)
            if not data['choices']:continue
            tokens=data['choices'][0]['token_ids']
            ids.extend(tokens)
            if tokens:t.append([(time.perf_counter()-start)*1000,len(tokens)])
    ms=(time.perf_counter()-start)*1000
    assert len(ids)==x['n']
    return dict(tag=x['tag'],stream=stream,ids=ids,equal=ids==next(iter(x['ys'].values())),times=t,ms=ms,tps=1000*len(ids)/ms,ttft=t[0][0] if stream else None,tpot=(t[-1][0]-t[0][0])/(len(ids)-1) if stream else None)
work=[x for x in map(json.loads,open('../raw/native.perf')) if x['b']==1 and x['j']==1 and x['tag'] in ['repeat','novel']]
snap(0)
with open('raw/'+mode+'.jsonl','w') as f:
    for x in work:
        for i in range(4):
            row=req(x,i>0)
            print(json.dumps(row),file=f,flush=True)
            print(row['tag'],i,row['equal'],row['tps'],flush=True)
        time.sleep(1)
        snap(x['tag'])
time.sleep(3)
