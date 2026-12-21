import os,json,torch
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
import instrument as ins
if __name__=='__main__':
    mode=os.environ['P12_MODE']
    ins.D.mkdir(parents=True,exist_ok=True)
    llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',max_model_len=4096,max_num_batched_tokens=4096,
        max_num_seqs=8,enable_prefix_caching=False,enforce_eager=True,gpu_memory_utilization=.70,generation_config='vllm',
        seed=5090,tensor_parallel_size=2,enable_expert_parallel=True,disable_custom_all_reduce=True,
        distributed_executor_backend='mp',**({} if mode=='native' else {'hf_overrides':{'architectures':['EP12OlmoeForCausalLM']}}))
    try:
        print(llm.apply_model(ins.setup),flush=True)
        def gen(n,k):
            p=json.load(open('inputs.json'))[0][:n]
            o=llm.generate([dict(prompt_token_ids=p)],SamplingParams(temperature=0,ignore_eos=True,max_tokens=k),use_tqdm=False)[0]
            return dict(prompt=p,ids=list(o.outputs[0].token_ids))
        gen(17,2)
        llm.apply_model(ins.begin)
        result=gen(17,4)
        print(llm.apply_model(ins.finish),flush=True)
        (ins.D/'tokens.json').write_text(json.dumps(result))
    finally:
        llm.llm_engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()
