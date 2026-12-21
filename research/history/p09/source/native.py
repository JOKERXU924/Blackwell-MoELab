import json,os
from pathlib import Path
from vllm import LLM, SamplingParams

if __name__=='__main__':
    model=LLM(model=os.environ['QWEN'],dtype='bfloat16',max_model_len=1024,
        max_num_seqs=8,max_num_batched_tokens=1024,enable_prefix_caching=False,
        enforce_eager=True,gpu_memory_utilization=0.3,generation_config='vllm',seed=5090)
    out=model.generate(['The capital of France is','Explain GPU memory in one sentence.'],
        SamplingParams(temperature=0,max_tokens=16),use_tqdm=False)
    data=[dict(prompt=x.prompt,prompt_ids=x.prompt_token_ids,ids=x.outputs[0].token_ids,
          text=x.outputs[0].text,finish=x.outputs[0].finish_reason) for x in out]
    assert len(data)==2 and all(x['ids'] for x in data)
    Path("raw/native.json").write_text(json.dumps(data,indent=2))
    print(data)
    a=model.generate(['The capital of France is'],SamplingParams(temperature=0,max_tokens=16,ignore_eos=True),use_tqdm=False)[0]
    Path('raw/native_one.json').write_text(json.dumps(dict(prompt_ids=a.prompt_token_ids,ids=a.outputs[0].token_ids)))
    model.llm_engine.engine_core.shutdown()
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    cleanup_dist_env_and_memory()
