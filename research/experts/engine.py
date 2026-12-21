import os,json,sys,time,torch
from pathlib import Path
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
raw=Path('raw')
limits=json.load(open('limits.json'))
mode=sys.argv[1]
assert mode in ('native','one','all')
bench=len(sys.argv)>2
opts={} if mode=='native' else {'hf_overrides':{'architectures':['GroupedOlmoeForCausalLM']}}
llm=LLM(model=os.environ['OLMOE'],dtype='bfloat16',tensor_parallel_size=1,
    max_model_len=4096,max_num_seqs=8,max_num_batched_tokens=4096,
    enable_prefix_caching=False,enforce_eager=True,gpu_memory_utilization=.70,
    generation_config='vllm',seed=5090,disable_custom_all_reduce=True,**opts)
model=llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model
def generate(ids):
    r=llm.generate([dict(prompt_token_ids=ids)],SamplingParams(temperature=0,ignore_eos=True,
        max_tokens=limits['decode_steps']),use_tqdm=False)[0]
    assert list(r.prompt_token_ids)==ids
    return list(r.outputs[0].token_ids)
inputs=json.load(open('inputs.json'))
prompts=[[510,5347,273,6181,310],inputs[0][:17],inputs[1][:65],inputs[2]]
def collect():
    logits=[]
    layers={}
    force=[]
    def save_logits(m,a,y):
        logits.append(y.detach().clone())
        if force:
            z=torch.full_like(y,-torch.inf)
            z[:,force.pop(0)]=0
            return z
    def observe(i):
        def pre(m,a,kw):
            if i not in layers:
                layers[i]=dict(x=kw['hidden_states'].clone(),router=kw['router_logits'].clone())
        def post(m,a,y):
            if 'y' not in layers[i]:layers[i]['y']=y.clone()
        return pre,post
    handles=[model.logits_processor.register_forward_hook(save_logits)]
    for i in (0,7,15):
        e=model.model.layers[i].mlp.experts
        pre,post=observe(i)
        handles.extend([e.register_forward_pre_hook(pre,with_kwargs=True),e.register_forward_hook(post)])
    data=[]
    for j,p in enumerate(prompts):
        logits.clear()
        layers.clear()
        if mode!='native':
            force[:]=json.load(open(raw/'native.json'))['outputs'][j]
        ids=generate(p)
        mat=torch.cat(logits).cpu()
        assert mat.shape==(8,50304) and torch.isfinite(mat).all() and not force
        if mode=='native':assert mat.argmax(1).tolist()==ids
        data.append(dict(prompt=p,ids=ids,logits=mat))
        if mode=='native' and j in (0,1,2):
            torch.save({i:{k:v.cpu() for k,v in rec.items()} for i,rec in layers.items()},raw/f'capture{len(p)}.pt')
    for h in handles:h.remove()
    torch.save(data,raw/(mode+'.pt'))
    report=dict(model=type(model).__name__,outputs=[r['ids'] for r in data],calls=getattr(model,'grouped_calls',{}))
    (raw/(mode+'.json')).write_text(json.dumps(report,indent=2))
    print(report)
def timing():
    samples=[]
    for p in [prompts[1],prompts[-1]]:
        for j in range(limits['warmup']+limits['repeats']):
            torch.cuda.synchronize()
            t=time.perf_counter_ns()
            ids=generate(p)
            torch.cuda.synchronize()
            samples.append(dict(prompt=len(p),round=j-limits['warmup'],ms=(time.perf_counter_ns()-t)/1e6,ids=ids))
    (raw/(mode+'_time.json')).write_text(json.dumps(samples))
    # Distinct run, excluded from timing.
    from collections import Counter
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        ids=generate(prompts[1])
        torch.cuda.synchronize()
    kernels=Counter(i.name for i in prof.events() if 'CUDA' in str(i.device_type))
    (raw/(mode+'_kernels.json')).write_text(json.dumps(kernels,indent=2))
    print('profile',[(k,v) for k,v in kernels.items() if 'branch_gemm' in k or 'fused_moe_kernel' in k])
try:
    if bench:timing()
    else:collect()
finally:
    llm.llm_engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
