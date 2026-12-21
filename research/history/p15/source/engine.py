import os,time,gc,json,torch
from pathlib import Path
from vllm import LLM,SamplingParams,ModelRegistry
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
R=Path('raw')
cfg=json.load(open('limits.json'))
def start(group=0):
    if group:
        os.environ['W8_GROUP']=str(group)
        ModelRegistry.register_model('W8OlmoeForCausalLM','model15:W8OlmoeForCausalLM')
    name='W8OlmoeForCausalLM' if group else 'GroupedOlmoeForCausalLM'
    llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',tensor_parallel_size=1,
        max_model_len=cfg['max_len'],max_num_seqs=1,max_num_batched_tokens=cfg['max_len'],
        enable_prefix_caching=False,enforce_eager=True,gpu_memory_utilization=.70,kv_cache_dtype='auto',
        num_gpu_blocks_override=cfg['kv_blocks'],block_size=16,
        generation_config='vllm',seed=5090,disable_custom_all_reduce=True,
        hf_overrides={'architectures':[name]})
    runner=llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    assert type(runner.model).__name__==name
    return llm,runner
def generate(llm,x,n):
    result=llm.generate([dict(prompt_token_ids=x)],SamplingParams(temperature=0,ignore_eos=True,max_tokens=n),use_tqdm=False)[0]
    assert list(result.prompt_token_ids)==x and len(result.outputs[0].token_ids)==n
    return list(result.outputs[0].token_ids)
def close(llm):
    llm.llm_engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
