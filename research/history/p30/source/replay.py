import json,os,sys,torch
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
import decode_worker
if __name__=='__main__':
 mode=os.environ['TEACH_MODE']
 dest=Path('raw')/('decode_'+mode)
 ids=None
 tp=1 if mode=='single' else 2
 opt={'distributed_executor_backend':'mp'} if tp==2 else {}
 if mode in ('exact','fullqkv'):opt['hf_overrides']={'architectures':['EP12OlmoeForCausalLM']}
 llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',tensor_parallel_size=tp,enable_expert_parallel=mode in ['epnative','ep','ep32','exact','fullqkv'],max_model_len=1024,max_num_batched_tokens=1024,max_num_seqs=8,seed=5090,enforce_eager=True,async_scheduling=False,gpu_memory_utilization=.7,block_size=16,num_gpu_blocks_override=256,enable_prefix_caching=False,generation_config='vllm',disable_custom_all_reduce=True,**opt)
 import functools,observe
 engine=llm.llm_engine
 try:
  for spec in os.getenv('CASES','base:base direct:direct direct:base').split():
   arm,schedule=spec.split(':')
   tag=arm+'_'+schedule
   req,steps=json.load(open(schedule+'.json'))
   print(tag,llm.apply_model(functools.partial(observe.install,arm=arm,tag=tag,schedule=schedule)),flush=True)
   got={}
   for h,(add,expect) in enumerate(steps):
    for k in add:
     p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=len(req[k]['ids']),detokenize=False)
     engine.add_request(k,dict(prompt_token_ids=req[k]['prompt']),p)
    z=engine.step()
    actual={r.request_id:list(r.outputs[0].token_ids) for r in z if r.outputs[0].token_ids}
    assert {k:len(v)-1 for k,v in actual.items()}==expect,(h,actual.keys(),expect)
    got.update(actual)
    if h%100==0:print(h,len(got),flush=True)
   assert not engine.has_unfinished_requests()
   json.dump(got,open(tag+'.json','w'))
   import stable
   print('VERIFIED',tag,llm.apply_model(stable.stats),flush=True)
   if arm=='stable': assert got==json.load(open('../p28/stable_base.json'))
   print('REPLAY',tag,len(got),[k for k in got if got[k]!=req[k]['ids']],flush=True)
 finally:
  engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
