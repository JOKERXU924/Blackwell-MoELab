import asyncio,httpx,time,json,sys,os,subprocess
from pathlib import Path
clock=time.perf_counter_ns
mode=sys.argv[1]
d=Path('raw',mode)
model='qwen' if mode.startswith('q') else 'olmoe'
path=Path(model+'.json')
if not path.exists():
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(os.environ[model.upper()])
    inputs=[t.encode(f'{i}. Explain the following example. '+('A GPU reads keys and values from memory to compute attention. '*24),add_special_tokens=False)[:128] for i in range(16)]
    assert len(set(map(tuple,inputs)))==16
    path.write_text(json.dumps(inputs))
inputs=json.loads(path.read_text())
async def run():
    clients=[httpx.AsyncClient(base_url='http://127.0.0.1:'+str(18750+i),trust_env=False,timeout=90) for i in range(2 if mode.endswith('replica') else 1)]
    async def trial(r,c,n):
        sem=asyncio.Semaphore(c)
        async def req(i):
            async with sem:
                x=dict(i=i,replica=i%len(clients),round=r,c=c,ids=[],times=[],prompt=inputs[i],error=None)
                body=dict(model=model,prompt=inputs[i],ignore_eos=True,temperature=0,max_tokens=32,return_token_ids=True,stream=True)
                x['start']=clock()
                try:
                    async with clients[x['replica']].stream('POST','/v1/completions',json=body) as res:
                        x['http']=res.status_code
                        res.raise_for_status()
                        async for line in res.aiter_lines():
                            if not line.startswith('data: '):continue
                            if line=='data: [DONE]':
                                x['done']=True
                                break
                            now=clock()
                            event=json.loads(line[6:])
                            x['id']=event['id']
                            y=event['choices'][0]
                            if y.get('prompt_token_ids') is not None:x['actual']=y['prompt_token_ids']
                            ids=y.get('token_ids') or []
                            if ids:
                                assert len(ids)==1
                                x['times'].append(now)
                                x['ids'].extend(ids)
                            if y.get('finish_reason'):x['finish']=y['finish_reason']
                    assert x['actual']==x['prompt'] and len(x['ids'])==32 and x['done'] and x['finish']=='length'
                except Exception as e:x['error']=repr(e)
                x['end']=clock()
                return x
        rows=await asyncio.gather(*(req(i) for i in range(n)))
        for x in rows: print(json.dumps(x),file=log,flush=True)
        assert not any(x['error'] for x in rows),[x['error'] for x in rows]
        print(mode,r,c,n,flush=True)
    for c in (1,8):
        await trial(0,c,8)
        for r in range(1,4):await trial(r,c,16)
    for a in clients:await a.aclose()
with open(d/'gpu.csv','w') as g,open(d/'requests.jsonl','w') as log:
    proc=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,memory.used,temperature.gpu,clocks.sm,power.draw,utilization.gpu','--format=csv,nounits','-lms','200'],stdout=g)
    try:asyncio.run(run())
    finally:
        proc.terminate()
        proc.wait()
