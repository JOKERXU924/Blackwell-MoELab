import asyncio,uuid,re,httpx
from aiohttp import web
from tokenizers import Tokenizer
from lease import *
tok=Tokenizer.from_file(os.environ['OLMOE']+'/tokenizer.json')
vocab=tok.get_vocab_size()
base='http://127.0.0.1:1875'
sem=asyncio.Semaphore(8)
jobs={}
def err(s,msg):
 return web.json_response({'error':{'message':msg,'type':'pd_error','code':s}},status=s)
class Job:
 def __init__(self,r,b,rid,limit):
  self.r,self.b,self.rid,self.limit=r,b,rid,limit
  self.g=uuid.uuid4().hex
  self.k='cmpl-'+self.g+'-0'
  self.chat='chat' in r.path
  self.ids=[]
  self.sent=''
  self.out=self.abort=None
  self.headers={'X-Request-Id':rid}
  self.state('queued')
 def state(self,s,**more):
  with open('raw/gateway.jsonl','a') as f:
   f.write(json.dumps(dict(id=self.rid,key=self.k,state=s,t=time.monotonic_ns(),**more))+'\n')
 def check(self):
  if self.abort:raise InterruptedError(self.abort)
 def envelope(self,choices):
  return dict(id=('chatcmpl-' if self.chat else 'cmpl-')+self.g,object=('chat.completion'+('.chunk' if self.b.get('stream') else '') if self.chat else 'text_completion'),created=self.created,model='olmoe',choices=choices)
 def usage(self):
  return dict(prompt_tokens=len(self.prompt),completion_tokens=len(self.ids),total_tokens=len(self.prompt)+len(self.ids))
 async def event(self,x):
  data=x if isinstance(x,str) else json.dumps(x,ensure_ascii=False)
  await self.out.write(('data: '+data+'\n\n').encode())
 async def emit(self,ids,finish=None):
  first=not self.ids
  self.ids.extend(ids)
  if self.abort or not self.b.get('stream'):return
  if first:
   self.out=web.StreamResponse(headers={**self.headers,'Content-Type':'text/event-stream','Cache-Control':'no-cache'})
   await self.out.prepare(self.r)
  text=tok.decode(self.ids)
  if not finish:text=text.rstrip('\ufffd')
  delta=text[len(self.sent):]
  self.sent=text
  y=dict(index=0,finish_reason=finish,logprobs=None)
  if self.chat:y.update(delta=dict(content=delta,**({'role':'assistant'} if first else {})))
  else:y.update(text=delta)
  if self.b.get('return_token_ids'):
   y.update(token_ids=ids)
   if first:y.update(prompt_token_ids=self.prompt)
  await self.event(self.envelope([y]))
 async def work(self):
  async with sem:
   self.started=True
   self.check()
   b=self.b
   self.created=int(time.time())
   self.state('prefilling')
   async with httpx.AsyncClient(trust_env=False,timeout=90) as c:
    if self.chat:
     t=await c.post(base+'1/tokenize',json=dict(model='olmoe',messages=b['messages'],add_generation_prompt=True))
     if t.status_code!=200:raise ValueError(t.text[:300])
     prompt=t.json()['tokens']
    else:prompt=b['prompt']
    if isinstance(prompt,list) and len(prompt)+self.limit>1024:raise ValueError('context exceeds 1024')
    h={'X-Request-Id':self.g}
    url='/v1/completions'
    shared=dict(model='olmoe',temperature=0,ignore_eos=b.get('ignore_eos',False),return_token_ids=True)
    p=await c.post(base+'1'+url,headers=h,json=dict(shared,prompt=prompt,max_tokens=1,kv_transfer_params=dict(do_remote_decode=self.limit>1,do_remote_prefill=False)))
    if 400<=p.status_code<500:raise ValueError(p.text[:400])
    p.raise_for_status()
    z=p.json()
    y=z['choices'][0]
    self.prompt=y['prompt_token_ids']
    if len(self.prompt)+self.limit>1024:raise ValueError('context exceeds 1024')
    if len(y['token_ids'])!=1:raise RuntimeError('invalid P output')
    self.check()
    finish=y['finish_reason']
    if self.limit==1 or finish=='stop':
     self.state('P_only')
     await self.emit(y['token_ids'],finish)
    else:
     kv=z['kv_transfer_params']
     if not kv or len(kv['remote_block_ids'])!=(len(self.prompt)+15)//16:raise RuntimeError('invalid KV metadata')
     self.state('kv_ready',n=len(self.prompt),first=y['token_ids'][0])
     await self.emit(y['token_ids'])
     await asyncio.sleep(self.delay)
     self.check()
     for port in ('1','2'):
      (await c.get(base+port+'/health')).raise_for_status()
     claim(self.k,kv)
     self.state('D_submitted')
     d=dict(shared,prompt=self.prompt+self.ids,max_tokens=self.limit-1,stream=True,kv_transfer_params=dict(kv,carry_first=True))
     done=verified=False
     finish=None
     async with c.stream('POST',base+'2'+url,headers=h,json=d) as res:
      res.raise_for_status()
      async for line in res.aiter_lines():
       if not line.startswith('data: '):continue
       if line=='data: [DONE]':
        done=True
        break
       if not verified:
        plan=json.loads(path(self.k,'plan').read_text())
        expected=(plan['remote']+15)//16
        if plan['local']+plan['remote']!=len(self.prompt):raise RuntimeError('coverage mismatch')
        proof=json.loads(path(self.k,'done').read_text()) if expected else dict(bytes=0,backend='local_APC')
        proof.update(plan)
        n=int(path(self.k,'first').read_text())
        if n!=1 or proof['bytes']!=expected*2097152:raise RuntimeError('KV proof failed')
        self.state('decoding',scheduled=n,**proof)
        verified=True
       item=json.loads(line[6:])['choices'][0]
       if self.abort:break
       finish=item.get('finish_reason')
       await self.emit(item.get('token_ids') or [],finish)
     self.check()
     if not done or not verified or not finish or (finish=='length' and len(self.ids)!=self.limit):raise RuntimeError('incomplete D stream')
    if self.out:
     if (b.get('stream_options') or {}).get('include_usage'):await self.event(dict(self.envelope([]),usage=self.usage()))
     await self.event('[DONE]')
     await self.out.write_eof()
     result=self.out
    else:
     text=tok.decode(self.ids)
     choice=dict(index=0,finish_reason=finish,logprobs=None)
     if self.chat:choice.update(message=dict(role='assistant',content=text))
     else:choice.update(text=text)
     if b.get('return_token_ids'):choice.update(token_ids=self.ids,prompt_token_ids=self.prompt)
     result=web.json_response(dict(self.envelope([choice]),usage=self.usage()),headers=self.headers)
    self.state('completed',tokens=self.ids)
    return result
 async def run(self):
  self.started=False
  task=asyncio.create_task(self.work())
  deadline=time.monotonic()+self.timeout
  try:
   while not task.done():
    await asyncio.wait({task},timeout=.03)
    if task.done():break
    if not self.r.transport or self.r.transport.is_closing():self.abort='cancelled'
    if time.monotonic()>deadline:self.abort='timeout'
    if self.abort:
     if not self.started:task.cancel()
     raise InterruptedError(self.abort)
   return task.result()
  except Exception as e:
   if isinstance(e,ConnectionResetError):self.abort='cancelled'
   code=499 if self.abort=='cancelled' else 504 if self.abort=='timeout' or isinstance(e,httpx.TimeoutException) else 400 if isinstance(e,ValueError) else 502
   msg=self.abort or str(e)[:400] or type(e).__name__
   self.state('cancelled' if code==499 else 'failed',code=code,reason=msg,sent=len(self.ids))
   if self.out:
    try:
     await self.event(dict(error=dict(message=msg,code=code)))
     await self.out.write_eof()
    except ConnectionError:pass
    return self.out
   return err(code,msg)
  finally:
   def drained(t):
    if not t.cancelled():t.exception()
    jobs.pop(self.rid,None)
    self.state('drained')
   task.add_done_callback(drained)
async def handle(r):
 try:
  b=await r.json()
  chat='chat' in r.path
  field='messages' if chat else 'prompt'
  if not isinstance(b,dict) or set(b)-{field,'max_tokens','max_completion_tokens','model','stream','stream_options','temperature','ignore_eos','request_id','return_token_ids','n'}:return err(400,'unsupported fields')
  value=b[field]
  if not value or (not chat and not (isinstance(value,str) or isinstance(value,list) and all(type(i)==int and 0<=i<vocab for i in value))):return err(400,'expected one prompt')
  if b.get('temperature',0)!=0 or b.get('n',1)!=1 or b.get('model')!='olmoe':return err(400,'only olmoe greedy n=1')
  n=b.get('max_completion_tokens',b.get('max_tokens',16))
  if type(n)!=int or not 1<=n<=1024 or not isinstance(b.get('stream_options',{}),dict) or any(type(b.get(k,False))!=bool for k in ['stream','ignore_eos','return_token_ids']):return err(400,'bad parameters')
  rid=r.headers.get('X-Request-Id',b.get('request_id',uuid.uuid4().hex))
  if not re.fullmatch('[A-Za-z0-9_.-]{1,96}',rid):return err(400,'bad request_id')
  timeout=float(r.headers.get('X-Timeout','60'))
  delay=float(r.headers.get('X-Test-Delay','0')) if os.getenv('INJECT') else 0
  if not 0<timeout<=180 or not 0<=delay<=20:return err(400,'bad timeout')
 except Exception:return err(400,'invalid request')
 if (root/'drain').exists():return err(503,'draining')
 if len(jobs)>=12:return err(429,'queue full')
 try:path(rid,'used').touch(exist_ok=False)
 except FileExistsError:return err(409,'duplicate request_id')
 j=jobs[rid]=Job(r,b,rid,n)
 j.delay,j.timeout=delay,timeout
 return await j.run()
async def cancel(r):
 j=jobs.get(r.match_info['id'])
 if not j:return err(404,'inactive')
 j.abort='cancelled'
 return web.json_response(dict(cancelling=j.rid))
async def sweep(app):
 # v0.11 polls notifications/expiration on engine steps, even after idle.
 while True:
  await asyncio.sleep(.25 if (root/'drain').exists() else 2)
  if (root/'drain').exists() and not jobs:
   (root/'idle').touch()
  if jobs:continue
  with guard():
   due=any(time.time()-p.stat().st_mtime>1 for p in root.glob('*.grant'))
  if due:
   try:
    async with httpx.AsyncClient(trust_env=False) as c:
     await c.post(base+'1/v1/completions',json=dict(model='olmoe',prompt=[17],max_tokens=1,temperature=0))
   except httpx.HTTPError as exc:print('sweep error',repr(exc),flush=True)
async def launch(app):app['sweep']=asyncio.create_task(sweep(app))
app=web.Application()
app.on_startup.append(launch)
for u in ('/v1/completions','/v1/chat/completions'):app.router.add_post(u,handle)
app.router.add_delete('/requests/{id}',cancel)
web.run_app(app,host='127.0.0.1',port=18750)
