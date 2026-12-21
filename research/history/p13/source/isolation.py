import asyncio,httpx,json
base='http://127.0.0.1:1875'
async def main():
 async with httpx.AsyncClient(timeout=40,trust_env=False) as c:
  async def req(p,i):
   body=dict(model='olmoe',prompt=prompts[i],temperature=0,ignore_eos=True,max_tokens=8,return_token_ids=True)
   r=await c.post(base+str(p)+'/v1/completions',json=body)
   r.raise_for_status()
   z=r.json()
   return dict(i=i,req=z['id'],prompt=z['choices'][0]['prompt_token_ids'],ids=z['choices'][0]['token_ids'])
  prompts=['The capital of France is','The next number after 25 is','Three popular programming languages are','The square root of 81 is','Once upon a time in a galaxy','def add(a, b):\n    return','An apple a day','A triangle has']
  ref=[await req(2,i) for i in range(8)]
  print(json.dumps(dict(mono=ref)),flush=True)
  assert len(set(tuple(x['ids']) for x in ref))==8
  for order in [range(8),reversed(range(8)),[5,2,7,0,4,6,3,1]]:
   rows=await asyncio.gather(*(req(0,i) for i in order))
   diffs=[x['i'] for x in rows if any(x[k]!=ref[x['i']][k] for k in ['ids','prompt'])]
   print(json.dumps(dict(batch=rows,differences=diffs)),flush=True)
asyncio.run(main())
