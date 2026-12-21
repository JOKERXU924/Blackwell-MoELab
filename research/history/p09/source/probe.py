import os,sys,json
from pathlib import Path
import torch
from vllm import LLM,SamplingParams
def inspect_model(model):
    import torch.distributed as dist
    data=[]
    for layer in model.model.layers:
        e=layer.mlp.experts
        data.append(dict(backend=type(e).__name__,method=type(e.quant_method).__name__,w13=list(e.w13_weight.shape),
            w2=list(e.w2_weight.shape),dtype=str(e.w2_weight.dtype),local=e.local_num_experts,rank=e.ep_rank,
            ep_size=e.ep_size,renorm=e.renormalize,k=e.top_k,placement=e.expert_map.tolist() if e.expert_map is not None else None))
    assert len(data)==16 and all(i==data[0] for i in data)
    return dict(rank=dist.get_rank(),world=dist.get_world_size(),layers=len(data),moe=data[0])
if __name__=='__main__':
    ep=sys.argv[1]=='ep2'
    llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',max_model_len=4096,max_num_seqs=8,
        max_num_batched_tokens=4096,enable_prefix_caching=False,enforce_eager=True,gpu_memory_utilization=.70,
        generation_config='vllm',seed=5090,tensor_parallel_size=2 if ep else 1,enable_expert_parallel=ep,
        disable_custom_all_reduce=True,**({'distributed_executor_backend':'mp'} if ep else {}))
    params=SamplingParams(temperature=0,max_tokens=4,ignore_eos=True)
    def generate():
        out=llm.generate(['The capital of France is'],params,use_tqdm=False)[0]
        return dict(prompt=out.prompt_token_ids,ids=out.outputs[0].token_ids)
    out=generate()
    ranks=llm.apply_model(inspect_model)
    print(ranks,flush=True)
    for i,r in enumerate(ranks):
        e=r['moe']
        assert e['local']==(32 if ep else 64) and e['k']==8 and not e['renorm']
        if ep:assert [j for j,k in enumerate(e['placement']) if k>=0]==list(range(i*32,i*32+32))
    assert len(ranks)==(2 if ep else 1) and len(out['ids'])==4
    if not ep:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            generate()
            torch.cuda.synchronize()
        from collections import Counter
        kernels=Counter(i.name for i in prof.events() if 'CUDA' in str(i.device_type))
        Path('raw/kernels.json').write_text(json.dumps(kernels,indent=2))
    Path('raw/probe_'+sys.argv[1]+'.json').write_text(json.dumps(dict(ranks=ranks,output=out),indent=2))
    llm.llm_engine.engine_core.shutdown()
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    cleanup_dist_env_and_memory()
