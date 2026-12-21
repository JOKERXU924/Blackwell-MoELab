"""Event-only worker harness. Single in-flight request, no profiler, same loaded weights."""
from pathlib import Path
import os,json,torch,types
from vllm.distributed.parallel_state import get_ep_group
from moelab_ep.model import OwnerMLP,merged_qk
from moelab_ep.owner import Arena
D=Path(os.environ['P12_ROOT'])/'raw'
saved={}
modes=['native','owner','reuse','merged','native_qk']
def init(m):
    saved['orig']=[(l.mlp,l.self_attn._apply_qk_norm) for l in m.model.layers]
    saved['pools']={mode:Arena(mode!='owner') for mode in modes}
    saved['handles']=[]
    saved['events']=[]
    saved['logits']=[]
    saved['kind']='idle'
    def first(mod,args):
        if saved['kind']=='time':
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            saved['events'].append([saved['mode'],e])
    def last(mod,args,y):
        if saved['kind']=='time':
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            saved['events'][-1].append(e)
    def sample(mod,args,y):
        if saved['kind']=='check':
            saved['logits'].append(y.detach().clone())
            if saved['forced']:
                z=torch.full_like(y,-torch.inf)
                z[:,saved['forced'].pop(0)]=0
                return z
    saved['handles']=[m.model.layers[0].register_forward_pre_hook(first),m.model.layers[-1].register_forward_hook(last),
                      m.logits_processor.register_forward_hook(sample)]
    return True
def switch(m,mode,kind,forced=None):
    assert mode in modes and not saved.get('forced')
    saved.update(mode=mode,kind=kind,forced=list(forced or []))
    for i,l in enumerate(m.model.layers):
        base,fn=saved['orig'][i]
        if mode in ('owner','reuse','merged'):
            l.mlp=OwnerMLP(base,saved['pools'][mode],get_ep_group().rank_in_group,i)
            l.mlp.calls=100
        else:l.mlp=base
        l.self_attn._apply_qk_norm=types.MethodType(merged_qk,l.self_attn) if mode in ('merged','native_qk') else fn
    return True
def done(m):
    torch.cuda.synchronize()
    assert not saved['forced']
    for h in saved['handles']:h.remove()
    r=get_ep_group().rank_in_group
    torch.save(torch.cat(saved['logits']).cpu(),D/f'trajectory{r}.pt')
    times=[dict(mode=mode,ms=a.elapsed_time(b)) for mode,a,b in saved['events']]
    (D/f'events{r}.json').write_text(json.dumps(times))
    saved.clear()
    return len(times)
