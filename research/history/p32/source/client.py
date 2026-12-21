import time,asyncio,aiohttp,sys,json,os,uuid
from pathlib import Path
P=json.load(open('plan.json'))
mode=sys.argv[1]
run=os.environ['RUN_ID']+'-'+mode
clock=time.monotonic_ns
root='http://127.0.0.1:1875'
ports='12' if mode in ['rep','pd'] else '1'
file=open('raw/'+mode+'.jsonl','a')
async def go(c,kind,j,jobs,hz,attempt):
 rid=f'{run}-{kind}-{j}-{hz}-{attempt}'
 if mode=='apc' and kind=='cold':
  async with c.post(root+'1/reset_prefix_cache') as z:assert z.status==200
 sem=asyncio.Semaphore(len(jobs))
 active=0
 start=clock()
 async def one(i,x):
  nonlocal active
  k=rid+'-'+str(i)
  port='0' if mode=='pd' else ports[i%len(ports)]
  url=root+port+'/v1/completions'
  tok=[];events=[];status='error';err='';http=0;reason=None;prompt=None
  if kind=='open':
   plan=start+round(i*1e9/hz)
   while clock()<plan:await asyncio.sleep(max(0,(plan-clock())/1e9))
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
 await asyncio.sleep(.5)
 return results
from measure import cfg,evaluate,queues,boundary,ref
import gc
async def main():
 d=Path.cwd()
 results=[]
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=P['timeout']),connector=aiohttp.TCPConnector(limit=0)) as c:
  for i in range(180):
   try:
    async with c.get(root+'1/health') as z:assert z.status==200
    break
   except Exception:await asyncio.sleep(1)
  else:raise RuntimeError('startup')
  for j in range(2):await go(c,'smoke',j,P['jobs'][:5],10,0)
  async def runpoint(rate,phase):
   for attempt in range(cfg['attempts']):
    items=P['jobs']*cfg['confirm_cycles' if phase=='confirm' else 'cycles']
    gc.collect()
    gc.disable()
    try:
     rr=await go(c,'open',phase,items,rate,attempt)
    finally:gc.enable()
    v=evaluate(d,rr[0]['run_id'],rate,phase,attempt,rr,queues(d))
    with open('raw/points.jsonl','a') as o:print(json.dumps(v),file=o)
    print('POINT',v['run'],v['valid'],v['sustainable'],*[round(v[k],2) if v[k]!=None else None for k in ('queue95','drift_ms','ttft50','tpot50','out_s','goodput')],v['diff'],flush=True)
    if v['valid']:
     results.append(v)
     return v
   raise RuntimeError('client lag; inspect all attempts')
  for hz in cfg['sweep']:
   await runpoint(hz,'sweep')
   n=cfg['stop_after_unstable']
   if hz>=cfg['min_stop_rate'] and len(results)>=n and not any(x['sustainable'] for x in results[-n:]):break
  # Fill the gaps around the highest passing rate and the first persistent queue crossing.
  def rates():
   return sorted([v['rate'] for v in results if v['phase']!='confirm' and v['sustainable']],reverse=True)
  valid,knee=boundary(results)
  extra=set()
  for x,y in zip(valid,valid[1:]):
   if x['sustainable']!=y['sustainable'] or y['rate']==knee:
    extra.update(range(x['rate']+1,y['rate']))
  if not valid[0]['sustainable'] or knee==valid[0]['rate']:
   extra.update([2,3])
  for hz in sorted(extra):await runpoint(hz,'refine')
  candidate=None
  for hz in rates():
   if (await runpoint(hz,'confirm'))['sustainable']:
    candidate=hz
    break
  if candidate==None:raise RuntimeError('no confirmed point')
  # Check the next level with the same longer stream. Keep contradictory outcomes.
  valid,knee=boundary(results)
  above=next((v['rate'] for v in valid if v['rate']>candidate),None)
  if above and not any(v['rate']==above and v['phase']=='confirm' for v in results):await runpoint(above,'confirm')
  print('CAPACITY',candidate,'KNEE',knee,'NEXT',above,flush=True)
asyncio.run(main())
