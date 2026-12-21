import httpx,json,time
for p in [18751,18752,18753]:
 for i in range(150):
  try:
   if httpx.get(f'http://127.0.0.1:{p}/health'+('check' if p==18753 else '')).is_success:break
  except httpx.HTTPError:pass
  time.sleep(1)
 else:raise RuntimeError(p)
body=dict(model='olmoe',prompt=json.load(open('../olmoe.json'))[0],temperature=0,return_token_ids=True,max_tokens=8)
for p in [18752,18753]:
 r=httpx.post(f'http://127.0.0.1:{p}/v1/completions',json=body,timeout=60)
 print(p,r.status_code,r.text,flush=True)
 r.raise_for_status()
 if p==18752:gold=r.json()['choices'][0]['token_ids']
 else:assert gold==r.json()['choices'][0]['token_ids']
print('OK')
