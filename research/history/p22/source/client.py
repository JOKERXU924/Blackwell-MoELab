import time,asyncio,aiohttp,sys,json,os,uuid
from pathlib import Path
P=json.load(open('plan.json'))
mode=sys.argv[1]
run=os.environ['RUN_ID']+'-'+mode
clock=time.monotonic_ns
root='http://127.0.0.1:1875'
ports='12' if mode in ['rep','pd'] else '1'
file=open('raw/'+mode+'.jsonl','a')
async def go(c,kind,j,jobs):
 rid=f'{run}-{kind}-{j}'
 if mode=='apc' and kind=='cold':
  async with c.post(root+'1/reset_prefix_cache') as z:assert z.status==200
 sem=asyncio.Semaphore(P['closed'] if kind=='closed' else 32)
 active=0
 start=clock()
 async def one(i,x):
  nonlocal active
  k=rid+'-'+str(i)
  port='0' if mode=='pd' else ports[i%len(ports)]
  url=root+port+'/v1/completions'
  tok=[];events=[];status='error';err='';http=0;reason=None;prompt=None
  if kind=='open':
   plan=start+x['at_ms']*1000000
   await asyncio.sleep(max(0,(plan-clock())/1e9))
  async with sem:
   if kind!='open':plan=clock()
   send=clock();active+=1;level=active
   try:
    async with c.post(url,json=dict(P['params'],prompt=x['ids'],max_tokens=x['out']),headers={'X-Request-Id':k}) as z:
     http=z.status
     if http!=200:raise RuntimeError((await z.text())[:300])
     done=False
     async for line in z.content:
      if not line.startswith(b'data:'):continue
      data=line[5:].strip()
      if data==b'[DONE]':done=True;break
      a=json.loads(data)
      if 'error' in a:raise RuntimeError(a)
      if not a['choices']:continue
      y=a['choices'][0]
      if y.get('prompt_token_ids'):prompt=y['prompt_token_ids']
      tokens=y.get('token_ids') or []
      if tokens:events.append([clock(),len(tokens)]);tok.extend(tokens)
      reason=y.get('finish_reason') or reason
     assert done and len(tok)==x['out'] and reason=='length',(done,len(tok),reason)
     assert prompt is None or prompt==x['ids']
     status='ok'
   except Exception as exc:
    err=repr(exc)
    status='reject' if 400<=http<500 else 'timeout' if isinstance(exc,asyncio.TimeoutError) else 'error'
   end=clock();active-=1
   row=dict(run_id=rid,key=k,mode=mode,kind=kind,round=j,i=i,tag=x['tag'],port=port,start=start,plan=plan,send=send,end=end,lag=(send-plan)/1e6,concurrent=level,status=status,http=http,reason=reason,error=err,events=events,ids=tok,output=len(tok),input=len(x['ids']) if status=='ok' else len(prompt or []),echo=prompt is not None)
   print(json.dumps(row),file=file,flush=True)
   return row
 results=await asyncio.gather(*(one(i,x) for i,x in enumerate(jobs)))
 fails=[x for x in results if x['status']!='ok']
 print(rid,len(results),len(fails),round(max(x['lag'] for x in results),2),[x['error'][:180] for x in fails[:1]],flush=True)
 if kind=='smoke' and fails:raise RuntimeError('stability gate')
 await asyncio.sleep(.2)
async def main():
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=P['timeout'])) as c:
  for i in range(180):
   try:
    for p in ports:
     async with c.get(root+p+'/health') as z:assert z.status==200
    break
   except Exception:await asyncio.sleep(1)
  else:raise RuntimeError('startup')
  for j in range(2):await go(c,'smoke',j,P['jobs'][:5])
  for j in range(P['rounds']):
   for kind in (['cold','hot','open','closed'] if mode=='apc' else ['open','closed']):
    await go(c,kind,j,P['jobs'])
asyncio.run(main())
