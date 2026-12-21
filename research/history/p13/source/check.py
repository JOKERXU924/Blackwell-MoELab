import json,httpx,uuid
from lease import *
def call(port,body,g):
 r=httpx.post('http://127.0.0.1:'+str(port)+'/v1/completions',json=body,headers={'X-Request-Id':g},timeout=30)
 r.raise_for_status()
 return r.json()
def sample(n):
 b=dict(model='olmoe',prompt=json.load(open('../olmoe.json'))[0][:n],temperature=0,return_token_ids=True,max_tokens=8,ignore_eos=True)
 g=uuid.uuid4().hex
 k='cmpl-'+g+'-0'
 def run(r,label,p,b):
  f=root/(r+'.capture')
  f.write_text(g+label)
  try:return call(p,b,g if label!='mono' else 'mono'+g)
  finally:f.unlink()
 m=run('D','mono',18752,b)
 p=run('P','P',18751,dict(b,max_tokens=1,kv_transfer_params=dict(do_remote_decode=True,do_remote_prefill=False)))
 kv=p['kv_transfer_params']
 claim(k,kv)
 d=run('D','D',18752,dict(b,prompt=b['prompt']+p['choices'][0]['token_ids'],max_tokens=7,kv_transfer_params=dict(kv,carry_first=True)))
 print(json.dumps(dict(g=g,n=n,m=m,p=p,d=d)),flush=True)
 assert path(k,'done').exists() and path(k,'first').read_text()=='1'
if __name__=='__main__':
 for n in [17,2,15,16,31,32,65,127,128]:sample(n)
