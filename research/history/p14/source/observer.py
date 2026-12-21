"""Read-only observer for v0.11.0. Preserve return values and scheduling policy."""
import os,json,time,inspect,functools
from collections import Counter
from pathlib import Path
active=False
def emit(event,**fields):
    msg=dict(t=time.monotonic_ns(),pid=os.getpid(),event=event,**fields)
    with open('raw/'+os.environ['CASE']+'-'+os.environ['ROLE']+'.jsonl','a') as f:
        f.write(json.dumps(msg)+'\n')

def snapshot(s,phase,**extra):
    kv=s.kv_cache_manager
    pool=kv.block_pool
    manager,=kv.coordinator.single_type_managers
    owners={k:[b.block_id for b in v if not b.is_null] for k,v in manager.req_to_blocks.items() if v}
    counts=Counter(i for ids in owners.values() for i in ids)
    refs={b.block_id:b.ref_cnt for b in pool.blocks if not b.is_null and b.ref_cnt}
    free=[b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    good=(dict(counts)==refs and all(len(set(v))==len(v) for v in owners.values())
          and len(free)==len(set(free))==pool.get_num_free_blocks()
          and not set(free).intersection(refs) and len(refs)+len(free)+1==len(pool.blocks))
    emit(phase,owners=owners,refs=refs,free=len(free),valid=good,
         status={k:r.status.name for k,r in s.requests.items()},**extra)

def register():
    global active
    if active:return
    from importlib.metadata import version
    assert version('vllm')=='0.11.0'
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    active=True
    def wrap(cls,name,after):
        orig=getattr(cls,name)
        @functools.wraps(orig)
        def observed(self,*a,**kw):
            x=orig(self,*a,**kw)
            after(self,x,*a,**kw)
            return x
        setattr(cls,name,observed)
    def init(s,x,*a,**kw):
        cfg=s.scheduler_config
        emit('config',cls=type(s).__name__,budget=s.max_num_scheduled_tokens,
             chunk=cfg.chunked_prefill_enabled,apc=s.kv_cache_manager.enable_caching,
             async_on=cfg.async_scheduling,blocks=len(s.kv_cache_manager.block_pool.blocks),
             block=s.block_size,signatures={n:str(inspect.signature(getattr(Scheduler,n))) for n in
             ['schedule','update_from_output','finish_requests','_free_request']})
    def schedule(s,x,*a,**kw):
        n=x.num_scheduled_tokens
        if n or s.requests and any(r.status.name=='PREEMPTED' for r in s.requests.values()):
            snapshot(s,'step',tokens=n,total=x.total_num_scheduled_tokens,
                     computed={k:s.requests[k].num_computed_tokens for k in n})
    def end(s,x,*a,**kw):
        if not s.requests or any(o.outputs and any(y.finish_reason is not None for y in o.outputs) for o in x.values()):
            snapshot(s,'update')
    def hits(s,x,request,*a,**kw):
        emit('hit',key=request.request_id,hit=x[1],prompt=request.num_prompt_tokens)
    def release(s,x,request,*a,**kw):
        emit('free',key=request.request_id,status=request.status.name,computed=request.num_computed_tokens)
    wrap(Scheduler,'__init__',init)
    wrap(Scheduler,'schedule',schedule)
    wrap(Scheduler,'update_from_output',end)
    wrap(Scheduler,'finish_requests',lambda s,x,*a,**kw:snapshot(s,'abort'))
    wrap(KVCacheManager,'get_computed_blocks',hits)
    wrap(KVCacheManager,'free',release)
    if os.getenv('MOELAB_MODE')=='all' or os.getenv('P12_MODE')=='merged':
        import torch
        def hook(m,args,out):
            if type(m).__name__ in ('GroupedMLP','OwnerMLP') and m.i in (0,15):
                count=m.counts[m.i] if hasattr(m,'counts') else m.calls
                emit('expert',layer=m.i,rank=getattr(m,'rank',0),calls=count,n=out.numel()//2048)
        torch.nn.modules.module.register_module_forward_hook(hook)
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    def scores(r,result,logits,*a,**kw):
        if logits is None or not r.input_batch.req_ids:return
        marker=Path('live/'+os.environ['CASE']+'.capture')
        if marker.exists():
            import torch
            tag=marker.read_text()
            torch.save(logits.detach().cpu(),Path('raw/logits')/(tag+'-'+os.environ['ROLE']+'-'+str(time.monotonic_ns())+'.pt'))
        val,idx=logits.detach().float().topk(2)
        emit('sample',keys=list(r.input_batch.req_ids),ids=idx.tolist(),values=val.tolist())
    wrap(GPUModelRunner,'_sample',scores)
