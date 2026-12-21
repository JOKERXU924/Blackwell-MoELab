import os,sys,json,time,torch
from pathlib import Path
from vllm import LLM,SamplingParams,ModelRegistry
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
R=Path('raw')
clock=time.perf_counter_ns
def load(mode):
    family=mode.split('_')[0]
    spec=mode.endswith('_ng') or mode=='mimo_mtp'
    opts={}
    if family=="mimo":
        import mimo_config
        mimo_config.register()
    if family in ('group','rowgroup'):
        os.environ['MOELAB_MODE']='all'
        opts['hf_overrides']={'architectures':['GroupedOlmoeForCausalLM']}
    if family in ('w8','roww8'):
        os.environ['W8_GROUP']='64'
        ModelRegistry.register_model('W8OlmoeForCausalLM','model15:W8OlmoeForCausalLM')
        opts['hf_overrides']={'architectures':['W8OlmoeForCausalLM']}
    if spec:
        opts['speculative_config']=dict(method='mtp',num_speculative_tokens=1,disable_padded_drafter_batch=True) if family=='mimo' else dict(method='ngram',num_speculative_tokens=4,prompt_lookup_min=2,prompt_lookup_max=5)
    model=os.environ['OLMOE'] if family!='mimo' else str(Path('../models/mimo').resolve())
    llm=LLM(model=model,dtype='bfloat16',tensor_parallel_size=1,pipeline_parallel_size=1,
        max_model_len=1024,max_num_seqs=16,max_num_batched_tokens=1024,
        enable_prefix_caching=family=='apc',enforce_eager=True,gpu_memory_utilization=.8,
        num_gpu_blocks_override=256,block_size=16,async_scheduling=False,
        generation_config='vllm',seed=5090,disable_custom_all_reduce=True,**opts)
    engine=llm.llm_engine
    core=engine.engine_core.engine_core
    runner=core.model_executor.driver_worker.worker.model_runner
    print(type(runner.model).__name__,type(getattr(runner,'drafter',None)).__name__,core.use_spec_decode,flush=True)
    assert bool(core.use_spec_decode)==spec
    # v0.11.0 InprocClient discards executed; match EngineCoreProc busy loop.
    import inspect
    assert "post_step" not in inspect.getsource(engine.engine_core.get_output)
    step=core.step_fn
    def complete_step():
        out,executed=step()
        core.post_step(executed)
        return out,executed
    core.step_fn=complete_step
    if mode=="mimo_mtp":mimo_config.verify(runner)
    return llm,engine,core,runner
def close(llm):
    llm.llm_engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
if __name__=='__main__':
    llm,e,c,r=load(sys.argv[1])
    try:
        y=llm.generate(['A B C D '*20],SamplingParams(temperature=0,max_tokens=16,ignore_eos=True),use_tqdm=False)
        print(y[0].outputs[0].token_ids)
    finally:close(llm)
