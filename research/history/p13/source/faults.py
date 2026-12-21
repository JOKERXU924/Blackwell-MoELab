import asyncio,httpx,uuid,subprocess
from lease import *
url='http://127.0.0.1:18750'
b=dict(model='olmoe',prompt=json.load(open('olmoe.json'))[0][:17],temperature=0,max_tokens=8,return_token_ids=True,ignore_eos=True)
gold=json.loads(open('raw/check.jsonl').readline())['m']['choices'][0]['token_ids']
def report(test,**data):print(json.dumps(dict(test=test,**data)),flush=True)
def states(i):
 return [x for x in map(json.loads,open('raw/gateway.jsonl')) if x['id']==i]
async def wait(i,s):
 for _ in range(400):
  if any(x['state']==s for x in states(i)):return
  await asyncio.sleep(.02)
 raise RuntimeError((i,s))
async def main():
 async with httpx.AsyncClient(timeout=40,trust_env=False) as c:
  prefix=uuid.uuid4().hex[:10]
  def name(i):return prefix+str(i)
  def post(i,delay=0,timeout=30,body=b):
   return c.post(url+'/v1/completions',json=body,headers={'X-Request-Id':name(i),'X-Test-Delay':str(delay),'X-Timeout':str(timeout)})
  async def probe(i):
   r=await post(i)
   assert r.json()['choices'][0]['token_ids']==gold,r.text
   report(i,status=r.status_code,ids=gold)
  await probe('normal')
  assert (await post('normal')).status_code==409
  assert (await post('bad',body=dict(b,kv_transfer_params={}))).status_code==400
  r=await post('one',body=dict(b,max_tokens=1))
  assert r.json()['choices'][0]['token_ids']==gold[:1]
  chat=dict(model='olmoe',messages=[dict(role='user',content='What is a cat?')],temperature=0,return_token_ids=True,max_tokens=8)
  for path_,body in [('/v1/chat/completions',chat),('/v1/completions',b)]:
   mono=(await c.post(url[:-1]+'2'+path_,json=body)).json()
   plain=(await c.post(url+path_,json=body)).json()
   stream=(await c.post(url+path_,json=dict(body,stream=True,stream_options=dict(include_usage=True)))).text
   events=[json.loads(x[6:]) for x in stream.splitlines() if x.startswith('data: {')]
   ids=[i for e in events for y in e['choices'] for i in y['token_ids']]
   report(path_,mono=mono,plain=plain,sse=stream)
   assert stream.count('[DONE]')==1 and ids==plain['choices'][0]['token_ids']==mono['choices'][0]['token_ids']
   assert events[-1]['usage']==plain['usage']
  async with c.stream('POST',url+'/v1/completions',json=dict(b,stream=True,max_tokens=256),headers={'X-Request-Id':name('drop')}) as r:
   async for line in r.aiter_lines():
    if line.startswith('data: '):
     await wait(name('drop'),'decoding')
     break
  await wait(name('drop'),'cancelled')
  assert (await post('drop')).status_code==409
  report('disconnect_no_retry',states=states(name('drop')))
  task=asyncio.create_task(post('delete',1))
  await wait(name('delete'),'kv_ready')
  assert (await c.delete(url+'/requests/'+name('delete'))).is_success
  assert (await task).status_code==499
  assert (await post('timeout',.8,.25)).status_code==504
  s=await post('mid',1,.5,dict(b,stream=True))
  assert 'error' in s.text and '[DONE]' not in s.text and (await post('mid')).status_code==409
  report('stream_timeout',sse=s.text)
  await asyncio.sleep(1)
  tasks=[asyncio.create_task(post('q'+str(i),2)) for i in range(8)]
  for i in range(8):await wait(name('q'+str(i)),'kv_ready')
  queue=await asyncio.gather(*(post('full'+str(i),0,.4) for i in range(6)))
  codes=sorted(r.status_code for r in queue)
  report('queue',codes=codes)
  assert codes==[429]*2+[504]*4
  results=await asyncio.gather(*tasks)
  assert all(r.is_success for r in results)
  expired=await post('expired',13)
  report('expired',status=expired.status_code,body=expired.text)
  assert expired.status_code>=400 and not any(x['state']=='transferring' for x in states(name('expired')))
  await probe('after_expiry')
  await asyncio.sleep(4)
  for role in ['D','P']:
   i='exit'+role
   t=asyncio.create_task(post(i,3))
   await wait(name(i),'kv_ready')
   subprocess.run(['bash','run.sh','stop',role],check=True)
   resp=await t
   report(i,status=resp.status_code,body=resp.text)
   assert resp.status_code==502
   assert (await post(i)).status_code==409
   await asyncio.sleep(4)
   subprocess.run(['bash','run.sh','lab',role],check=True)
   for _ in range(100):
    try:
     if (await c.get(url[:-1]+('1' if role=='P' else '2')+'/health')).is_success:break
    except httpx.HTTPError:pass
    await asyncio.sleep(1)
   else:raise RuntimeError(role)
   await probe('recover'+role)
   await asyncio.sleep(3)
  report('PASS',prefix=prefix)
asyncio.run(main())
