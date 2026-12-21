import json,httpx,time,re
from pathlib import Path
c=httpx.Client(base_url='http://127.0.0.1:18750',trust_env=False,timeout=60)
log=open('raw/api.jsonl','w')
def save(**kw): print(json.dumps(kw),file=log,flush=True)
base=dict(model='qwen',temperature=0,max_tokens=16,ignore_eos=True,return_token_ids=True)
def post(path,status=200,**kwargs):
    req=base|kwargs
    r=c.post(path,json=req)
    save(req=req,status=r.status_code,response=r.json())
    assert r.status_code==status,r.text[:300]
    return r.json()
def stream(path,cancel=False,**kwargs):
    req=base|kwargs|dict(stream=True)
    ids=[]
    save(req=req)
    with c.stream('POST',path,json=req) as r:
        r.raise_for_status()
        for s in r.iter_lines():
            if not s.startswith('data: '):continue
            save(data=s)
            if s=='data: [DONE]':
                assert not cancel
                return ids
            x=json.loads(s[6:])
            ids+=x['choices'][0].get('token_ids') or []
            if cancel and len(ids)>=2:return x['id']
    raise RuntimeError()
chat='/v1/chat/completions'
p='/v1/completions'
msg=[dict(role='user',content='What is 3 + 4?')]
one=post(chat,messages=msg)
assert stream(chat,messages=msg)==one['choices'][0]['token_ids']
native=json.load(open('raw/native_one.json'))
assert post(p,prompt=native['prompt_ids'])['choices'][0]['token_ids']==native['ids']
assert post(p,prompt=[42]*1023,max_tokens=1)['choices'][0]['finish_reason']=='length'
post(p,400,prompt=[42]*1024,max_tokens=1)
post(p,400,prompt=[42],max_tokens=-1)
post(p,404,prompt=[42],model='missing')
rid=stream(p,True,prompt=[42],max_tokens=512)
for _ in range(50):
    time.sleep(.2)
    vals=[float(s.split()[-1]) for s in c.get('/metrics').text.splitlines() if re.match(r'vllm:num_requests_(running|waiting)[{ ]',s)]
    abort=[s for s in Path('raw/qsingle/server0.log').read_text().splitlines() if rid in s and 'aborted' in s]
    if abort and len(vals)>=2 and not any(vals):break
save(cancel=rid,abort=abort,queue=vals,health=c.get('/health').status_code)
assert abort and len(vals)>=2 and not any(vals) and c.get('/health').is_success
print('PASS',rid)
