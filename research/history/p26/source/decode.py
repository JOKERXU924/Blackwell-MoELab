import json,os,sys,torch
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
import decode_worker
if __name__=='__main__':
 mode=os.environ['TEACH_MODE']
 dest=Path('raw')/('decode_'+mode)
 dest.mkdir()
 ids=json.load(open('evidence/p15/inputs.json'))
 tp=1 if mode=='single' else 2
 opt={'distributed_executor_backend':'mp'} if tp==2 else {}
 if mode in ('exact','fullqkv'):opt['hf_overrides']={'architectures':['EP12OlmoeForCausalLM']}
 llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',tensor_parallel_size=tp,enable_expert_parallel=mode in ['epnative','ep','ep32','exact','fullqkv'],max_model_len=1024,max_num_batched_tokens=1024,max_num_seqs=8,seed=5090,enforce_eager=True,async_scheduling=False,gpu_memory_utilization=.7,block_size=16,num_gpu_blocks_override=256,enable_prefix_caching=False,generation_config='vllm',disable_custom_all_reduce=True,**opt)
 try:
  print(llm.apply_model(decode_worker.install),flush=True)
  outputs=[]
  for x in ids:
   res=llm.generate([dict(prompt_token_ids=x[:-1])],SamplingParams(temperature=0,ignore_eos=True,max_tokens=16),use_tqdm=False)[0]
   outputs.append(list(res.outputs[0].token_ids))
  (dest/'ids.json').write_text(json.dumps(outputs))
  print('PASS',mode,len(outputs))
 finally:
  llm.llm_engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
