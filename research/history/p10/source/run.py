import os,sys,json
from pathlib import Path
from importlib.metadata import entry_points

def inspect_worker(model):
    import sys,os,torch,torch.distributed as dist
    from vllm import ModelRegistry
    from vllm.plugins import load_general_plugins
    alias='MoelabOlmoeForCausalLM'
    entry=sys.modules.get('moelab_probe')
    original=ModelRegistry.models.get(alias)
    before=getattr(entry,'registrations',0)
    load_general_plugins()
    load_general_plugins()
    if entry:
        entry.register()
        entry.register()
    expert=model.model.layers[0].mlp.experts
    method=expert.quant_method
    return dict(pid=os.getpid(),rank=dist.get_rank(),world=dist.get_world_size(),
        device=torch.cuda.current_device(),model=type(model).__name__,module=type(model).__module__,
        expert=type(expert).__name__,local=expert.local_num_experts,
        method=type(method).__name__,modular=type(getattr(method,'fused_experts',None)).__name__,
        plugin=getattr(entry,'__file__',None),registered=original is not None,
        original_count=before,registrations=getattr(entry,'registrations',0),
        attempts=getattr(entry,'attempts',0),same_entry=ModelRegistry.models.get(alias) is original,
        calls=getattr(model,'probe_calls',None),rows=getattr(model,'probe_rows',None))

if __name__=='__main__':
    from vllm import LLM,SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    mode=sys.argv[1]
    assert mode in ('count','off','native')
    eps=[e for e in entry_points(group='vllm.general_plugins') if e.name=='moelab_probe']
    assert len(eps)==1 and eps[0].value=='moelab_probe:register'
    kwargs={'hf_overrides':{'architectures':['MoelabOlmoeForCausalLM']}} if mode=='count' else {}
    llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',max_model_len=4096,
        max_num_seqs=8,max_num_batched_tokens=4096,enable_prefix_caching=False,
        enforce_eager=True,gpu_memory_utilization=.70,generation_config='vllm',seed=5090,
        tensor_parallel_size=2,enable_expert_parallel=True,distributed_executor_backend='mp',
        disable_custom_all_reduce=True,**kwargs)
    try:
        data=dict(mode=mode,entry=eps[0].value,allow=os.environ['VLLM_PLUGINS'],overrides=kwargs,
                  states=[llm.apply_model(inspect_worker)],requests=[])
        for length,n in [(5,4),(17,7)]:
            ids=[510,5347,273,6181,310] if length==5 else json.load(open('inputs.json'))[0][:length]
            out=llm.generate([dict(prompt_token_ids=ids)],SamplingParams(temperature=0,max_tokens=n,ignore_eos=True),use_tqdm=False)[0]
            assert out.prompt_token_ids==ids and len(out.outputs[0].token_ids)==n
            data['requests'].append(dict(prompt=ids,output=out.outputs[0].token_ids))
            data['states'].append(llm.apply_model(inspect_worker))
        Path('raw',mode+'.json').write_text(json.dumps(data,indent=2))
    finally:
        llm.llm_engine.engine_core.shutdown()
        cleanup_dist_env_and_memory()
