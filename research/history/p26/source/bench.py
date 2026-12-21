import json,os,sys,torch
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
import decode_worker
if __name__=='__main__':
 mode=os.environ['TEACH_MODE']
 dest=Path('raw')/('decode_'+mode)
 ids=json.load(open('evidence/p15/inputs.json'))
 tp=1 if mode=='single' else 2
 opt={'distributed_executor_backend':'mp'} if tp==2 else {}
 if mode in ('exact','fullqkv'):opt['hf_overrides']={'architectures':['EP12OlmoeForCausalLM']}
 llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',tensor_parallel_size=tp,enable_expert_parallel=mode in ['epnative','ep','ep32','exact','fullqkv'],max_model_len=1024,max_num_batched_tokens=1024,max_num_seqs=8,seed=5090,enforce_eager=True,async_scheduling=False,gpu_memory_utilization=.7,block_size=16,num_gpu_blocks_override=256,enable_prefix_caching=False,generation_config='vllm',disable_custom_all_reduce=True,**opt)
 import time,functools,switch,csv
 expected=json.load(open('expected.json'))
 arms=['base','norm','direct']
 def flip(a,verify=False):print(a,verify,llm.apply_model(functools.partial(switch.arm,mode=a,verify=verify)),flush=True)
 engine=llm.llm_engine
 def call(i):
  p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=16,detokenize=False)
  start=time.perf_counter_ns()
  engine.add_request(str(start),dict(prompt_token_ids=ids[i][:-1]),p)
  times=[]
  while engine.has_unfinished_requests():
   z=engine.step()
   if z:times.append(time.perf_counter_ns())
  assert len(times)==16 and list(z[0].outputs[0].token_ids)==expected[i]
  return [(times[0]-start)/1e6,(times[-1]-times[0])/15e6,(times[-1]-start)/1e6]
 try:
  passed=[]
  for a in arms:
   flip(a,True)
   for i in range(16):call(i)
   rows=list(map(json.loads,open('raw/'+a+'.jsonl')))
   counts=llm.apply_model(switch.stats)
   print(a,counts,len(rows),max(x['maxabs'] for x in rows),flush=True)
   assert sum(x['n'] for x in rows if x['kind']=='teacher')==846 and len(rows)==272
   assert a!='direct' or counts==[3840,3840]
   assert not any(x['bad'] or x['diff'] for x in rows)
   passed.append(a)
  with open('raw/bench.csv','x') as f:
   w=csv.writer(f);w.writerow(['arm','round','doc','ttft','tpot','e2e'])
   for j in range(3):
    for a in passed[j:]+passed[:j]:
     flip(a)
     call(0)
     for i in range(16):w.writerow([a,j,i,*call(i)])
     f.flush()
 finally:
  llm.llm_engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
