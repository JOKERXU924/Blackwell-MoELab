import json,os,sys,torch
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
if __name__=='__main__':
 mode=os.environ['TEACH_MODE']
 dest=Path('raw')/('decode_'+mode)
 ids=None
 tp=1 if mode=='single' else 2
 opt={'distributed_executor_backend':'mp'} if tp==2 else {}
 if mode in ('exact','fullqkv'):opt['hf_overrides']={'architectures':['EP12OlmoeForCausalLM']}
 graph=os.environ["P31"]!="bmm"
 cfg=dict(level=0,cudagraph_mode="FULL_DECODE_ONLY" if graph else "NONE",cudagraph_capture_sizes=list(range(1,9)))
 llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',tensor_parallel_size=tp,enable_expert_parallel=mode in ['epnative','ep','ep32','exact','fullqkv'],max_model_len=1024,max_num_batched_tokens=1024,max_num_seqs=8,seed=5090,enforce_eager=not graph,compilation_config=cfg,async_scheduling=False,gpu_memory_utilization=.7,block_size=16,num_gpu_blocks_override=256,enable_prefix_caching=False,generation_config='vllm',disable_custom_all_reduce=True,**opt)
 import watch,functools
 engine=llm.llm_engine
 ref=json.load(open('reference.json'))
 try:
  for schedule in ('base','direct'):
   tag=os.environ['ARM']+'_'+schedule
   jobs=json.load(open('plan.json'))['jobs']
   steps=json.load(open(schedule+'.json'))
   print(tag,llm.apply_model(functools.partial(watch.start,tag=tag)),flush=True)
   got={}
   for h,(add,expect) in enumerate(steps):
    for k in add:
     p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=jobs[int(k)%50]['out'],detokenize=False)
     engine.add_request(k,dict(prompt_token_ids=jobs[int(k)%50]['ids']),p)
    z=engine.step()
    actual={r.request_id:list(r.outputs[0].token_ids) for r in z if r.outputs[0].token_ids}
    assert {k:len(v)-1 for k,v in actual.items()}==expect,(h,actual.keys(),expect)
    got.update(actual)
    if h%200==0:print(h,len(got),flush=True)
   assert not engine.has_unfinished_requests()
   counts=llm.apply_model(watch.finish)
   json.dump(counts,open(tag+'.stats','w'))
   json.dump(got,open(tag+'.json','w'))
   diff=[k for k in got if got[k]!=ref[k]]
   print('REPLAY',tag,len(got),diff,[a['replay'] for a in counts],flush=True)
   assert got==ref and all(bool(a['replay'])==graph for a in counts)
 finally:
  engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
