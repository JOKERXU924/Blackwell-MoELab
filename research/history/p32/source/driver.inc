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
