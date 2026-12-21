import json,os,time,torch
from pathlib import Path
from vllm.distributed.parallel_state import get_world_group,get_tp_group,get_dp_group,get_ep_group,get_pp_group
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
D=Path(os.environ['P12_ROOT'])/'raw'/os.environ['P12_MODE']
rank=lambda:get_world_group().rank
state={}
def setup(model):
    r=rank()
    groups={k:dict(members=g.ranks,local=g.rank_in_group,name=g.unique_name) for k,g in zip(
        ['world','tp','ep','dp','pp'],[get_world_group(),get_tp_group(),get_ep_group(),get_dp_group(),get_pp_group()])}
    for i,l in enumerate(model.model.layers):
        e=l.mlp.experts
        assert e.expert_map.tolist()==[j%32 if j//32==r else -1 for j in range(64)]
        assert e.local_num_experts==32 and e.top_k==8 and not e.renormalize
    (D/f'groups{r}.json').write_text(json.dumps(dict(pid=os.getpid(),rank=r,groups=groups,device=torch.cuda.current_device(),
        cls=type(model).__name__,weights=list(e.w13_weight.shape),dtype=str(e.w13_weight.dtype),expert_map=e.expert_map.tolist()),indent=2))
    assert all(groups[n]['members']==[0,1] for n in ['world','tp','ep'])
    assert groups['dp']['members']==[r] and groups['pp']['members']==[r]
    return groups
def begin(model):
    s=state
    s.update(step=-1,layer=-1,part='embed',calls=[],layers=[],logits=[],handles=[],orig=[],events=[],counts=[])
    def hook(m,pre=None,post=None):
        if pre:s['handles'].append(m.register_forward_pre_hook(pre))
        if post:s['handles'].append(m.register_forward_hook(post))
    def step(m,a):
        s.update(step=s['step']+1,part='embed',layer=-1)
    hook(model.model.embed_tokens,pre=step)
    def logits(m,a,y):
        if y is not None:s['logits'].append(y.detach().clone())
    hook(model.logits_processor,post=logits)
    def ev():
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    def span(tag):
        cm=torch.profiler.record_function(tag)
        cm.__enter__()
        return cm
    def layer(i):
        def pre(m,a):
            s.update(layer=i,part='attn',start=ev(),ctx=span(f"L/{s['step']}/{i}"))
        def moe(m,a):
            s.update(part='moe',middle=ev())
        def post(m,a,y):
            stop=ev()
            s['ctx'].__exit__(None,None,None)
            s['layers'].append((s['step'],i,s['start'],s['middle'],stop))
            s.update(part='head',layer=-1)
        def gate(m,a,y):
            # Preserve router values only. Reconstruct counts AFTER the trace.
            s['counts'].append((s['step'],i,y[0].detach()))
        l=model.model.layers[i]
        hook(l,pre,post)
        hook(l.mlp,moe)
        hook(l.mlp.gate,post=gate)
    for i in range(16):layer(i)
    def wrap(g,group,name):
        fn=getattr(g,name)
        def traced(x,*a,**kw):
            idx=len(s['calls'])
            rec=dict(seq=idx,step=s['step'],layer=s['layer'],part=s['part'],group=group,api=name,
                shape=list(x.shape),bytes=x.numel()*x.element_size(),dtype=str(x.dtype),stream=torch.cuda.current_stream().cuda_stream)
            s['calls'].append(rec)
            with torch.profiler.record_function(f"C/{idx}"):
                start=ev()
                t=time.perf_counter_ns()
                y=fn(x,*a,**kw)
                rec['cpu_us']=(time.perf_counter_ns()-t)/1000
                s['events'].append((start,ev()))
            return y
        s['orig'].append((g,name,fn))
        setattr(g,name,traced)
    for g,k in [(get_tp_group(),'tp'),(get_ep_group(),'ep'),(get_dp_group(),'dp')]:
        for n in ['all_reduce','all_gather','gather','reduce_scatter','dispatch','combine']:
            if hasattr(g,n):wrap(g,k,n)
    s['prof']=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
    s['prof'].start()
    return True
def finish(model):
    s=state
    r=rank()
    torch.cuda.synchronize()
    s['prof'].stop()
    for h in s['handles']:h.remove()
    for g,n,fn in s['orig']:setattr(g,n,fn)
    s['prof'].export_chrome_trace(str(D/f'kineto{r}.json'))
    for c,(a,b) in zip(s['calls'],s['events']):c['event_us']=a.elapsed_time(b)*1000
    layers=[]
    for (step,i,a,b,c),(j,h,v) in zip(s['layers'],s['counts'],strict=True):
        assert (step,i)==(j,h)
        _,idx,_=fused_topk(v,v,8,False)
        counts=torch.bincount(idx.flatten(),minlength=64).tolist()
        layers.append(dict(step=step,layer=i,t=v.shape[0],counts=counts,local=sum(counts[32*r:32*r+32]),
            counts_network_bytes=0,layer_us=a.elapsed_time(c)*1000,moe_us=b.elapsed_time(c)*1000))
    if s['logits']:torch.save(torch.cat(s['logits']).cpu(),D/f'logits{r}.pt')
    (D/f'trace{r}.json').write_text(json.dumps(dict(calls=s['calls'],layers=layers,allocations=getattr(getattr(model,'pool',None),'allocations',None),counter=getattr(model.model.layers[0].mlp,'calls',None))))
    s.clear()
    return len(layers)
