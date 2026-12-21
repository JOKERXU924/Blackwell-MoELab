import asyncio,httpx,json,time,uuid
async def main():
 async with httpx.AsyncClient(timeout=50,trust_env=False) as c:
  base='http://127.0.0.1:1875'
  b=dict(model='olmoe',prompt=json.load(open('olmoe.json'))[0][:17],temperature=0,ignore_eos=True,return_token_ids=True,max_tokens=8)
  load=[asyncio.create_task(c.post(base+'2/v1/completions',json=dict(b,max_tokens=320))) for _ in range(8)]
  await asyncio.sleep(.6)
  rid=uuid.uuid4().hex
  t=time.monotonic()
  q=asyncio.create_task(c.post(base+'0/v1/completions',headers={'X-Request-Id':rid},json=b))
  while not q.done():
   lines=(await c.get(base+'2/metrics')).text.splitlines()
   print(json.dumps(dict(rid=rid,elapsed=time.monotonic()-t,stats=[x for x in lines if x.startswith(('vllm:num_requests_running','vllm:num_requests_waiting'))])),flush=True)
   await asyncio.sleep(.4)
  r=await q
  print(json.dumps(dict(rid=rid,response=r.json(),elapsed=time.monotonic()-t)))
  assert r.json()['choices'][0]['token_ids']==json.loads(open('raw/check.jsonl').readline())['m']['choices'][0]['token_ids']
  assert all(x.is_success for x in await asyncio.gather(*load))
asyncio.run(main())
