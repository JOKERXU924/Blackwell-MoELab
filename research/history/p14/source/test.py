import asyncio,json,sys,time,uuid,httpx
from pathlib import Path
mode=sys.argv[1]
pd=mode.startswith('pd')
url='http://127.0.0.1:'+('18750' if pd else ('18752' if mode=='asyncbare' else '18751'))+'/v1/completions'
out=open('raw/'+mode+'.requests','w')
def record(**x):
    print(json.dumps(x),file=out,flush=True)
seed=json.load(open('../olmoe.json'))[0]
def prompt(i,n):
    return ([i]+seed*9)[:n]
async def main():
    async with httpx.AsyncClient(timeout=45,trust_env=False) as c:
        async def run(tag,ids,n=8,cancel=False):
            rid=uuid.uuid4().hex
            b=dict(model='olmoe',temperature=0,ignore_eos=True,max_tokens=n,return_token_ids=True,prompt=ids,stream=True)
            t=time.perf_counter_ns()
            status=0
            tokens=[]
            times=[]
            actual=None
            done=False
            error=None
            key=None
            try:
                async with c.stream('POST',url,headers={'X-Request-Id':rid},json=b) as r:
                    status=r.status_code
                    if status!=200:error=(await r.aread()).decode()[:500]
                    async for line in r.aiter_lines():
                        if not line.startswith('data: '):continue
                        if line=='data: [DONE]':
                            done=True
                            break
                        z=json.loads(line[6:])
                        if 'error' in z:
                            error=z['error']
                            break
                        key=z['id']+'-0'
                        y=z['choices'][0]
                        actual=y.get('prompt_token_ids') or actual
                        for token in y.get('token_ids') or []:
                            tokens.append(token)
                            times.append((time.perf_counter_ns()-t)/1e6)
                        if cancel and len(tokens)>=3:break
            except Exception as e:error=repr(e)
            ok=(status==400 if tag=='over' else not error and actual==ids and
                ((len(tokens)==3 and not done) if cancel else done and len(tokens)==n))
            record(name=tag,rid=rid,key=key,status=status,ok=ok,prompt=ids,n=n,ids=tokens,times=times,start=t,
                   ms=(time.perf_counter_ns()-t)/1e6,error=error)
            if not ok:print('FAIL',tag,status,error,flush=True)
        await run('warmup',prompt(701,17))
        for i in range(4):
            x=prompt(800+i,257)
            await run('cold'+str(i),x)
            await run('hot'+str(i),x)
            await run('shared'+str(i),x[:240]+[790+i]*17)
            await run('private'+str(i),prompt(900+i,257))
        await run('aligned',prompt(777,128))
        await run('alignedHot',prompt(777,128))
        await asyncio.gather(*(run('mix'+str(i),prompt(8000+i,n),16) for i,n in enumerate([385,9,131,31])))
        await run('prime',prompt(303,129))
        await asyncio.gather(*(run('fan'+str(i),prompt(303,128)+[555+i],16) for i in range(4)))
        await run('cancel',prompt(432,65),128,True)
        await asyncio.sleep(.4)
        await run('after',prompt(432,65))
        await run('limit',prompt(567,1016),8)
        await run('over',prompt(568,1017),8)
        await asyncio.sleep(.2)
        await asyncio.gather(*(run('pressure'+str(i),prompt(1100+i,145),40) for i in range(8)))
        await run('final',prompt(701,17))
        if mode in ('pdchunk','pdcache','pdcombo','ref','small','medium','cache128','room','roomnative'):
            marker=Path('live/'+mode+'.capture')
            for phase in ('cold','hot'):
                await asyncio.sleep(.1)
                marker.write_text(mode+'-'+phase)
                try:await run('probe_'+phase,prompt(4111,257))
                finally:marker.unlink()
        await asyncio.sleep(4 if pd else .4)
        for port in ([18751,18752] if pd else [18752 if mode=='asyncbare' else 18751]):
            data=(await c.get(f'http://127.0.0.1:{port}/metrics')).text
            Path('raw/'+mode+str(port)+'.metrics').write_text('\n'.join(x for x in data.splitlines() if x.startswith(('vllm:num_requests','vllm:kv_cache_usage','vllm:prefix_cache','vllm:num_preemptions'))))
asyncio.run(main())
