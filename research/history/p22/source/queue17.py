import time,os,json
installed=False
def register():
 global installed
 if installed:return
 from vllm.v1.core.sched.scheduler import Scheduler as S
 from vllm.v1.core.kv_cache_manager import KVCacheManager as K
 installed=True
 def emit(**kv):
  with open('raw/'+os.environ['CASE']+'-'+os.environ['ROLE']+'.queue','a') as f:
   print(json.dumps(kv),file=f)
 add,step,hit=S.add_request,S.schedule,K.get_computed_blocks
 pending={}
 def begin(s,request,*a,**kw):
  pending[request.request_id]=time.monotonic_ns()
  return add(s,request,*a,**kw)
 def schedule(s):
  z=step(s)
  t=time.monotonic_ns()
  for k,n in z.num_scheduled_tokens.items():
   if k in pending:
    emit(key=k,t=t,queue_ms=(t-pending.pop(k))/1e6,first_n=n,waiting=len(s.waiting),running=len(s.running),apc=s.kv_cache_manager.enable_caching,chunk=s.scheduler_config.chunked_prefill_enabled,async_on=s.scheduler_config.async_scheduling)
  return z
 def cache(s,request,*a,**kw):
  x=hit(s,request,*a,**kw)
  emit(key=request.request_id,hit=x[1])
  return x
 S.add_request=begin
 S.schedule=schedule
 K.get_computed_blocks=cache

 original_free=K.free
 def after_free(manager,request):
  result=original_free(manager,request)
  emit(key=request.request_id,free_blocks=manager.block_pool.get_num_free_blocks(),t=time.monotonic_ns())
  return result
 K.free=after_free
