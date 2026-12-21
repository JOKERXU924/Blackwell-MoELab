import torch
from vllm.distributed.parallel_state import get_tp_group
def setup(m,out,rank,precise):
    if out.name in ('teacher_fullqkv','teacher_exact'):
        import parity
        parity.install(m,out.name=='teacher_fullqkv')
    cache={}
    torch.backends.cuda.matmul.allow_tf32=False
    def record(name):
        def hook(_,args,y):
            if rank==0:
                if isinstance(y,tuple):y=y[0]
                cache[name]=y.detach().clone()
        return hook
    for i,l in enumerate(m.model.layers):
        for k,module in [('norm',l.input_layernorm),('attention',l.self_attn),('post',l.post_attention_layernorm),('router',l.mlp.gate),('mlp',l.mlp)]:
            module.register_forward_hook(record(f'{i:02d}.{k}'))
        if precise:
            op=l.self_attn.o_proj
            assert op.bias is None and op.input_is_parallel and op.reduce_results
            def project(x,op=op):
                partial=torch.nn.functional.linear(x.float(),op.weight.float())
                return get_tp_group().all_reduce(partial).to(x.dtype),None
            op.forward=project
    def flush(step):
        if rank==0:
            assert len(cache)==80,len(cache)
            torch.save({k:v.cpu() for k,v in cache.items()},out/f'trace{step}.pt')
            cache.clear()
    return flush
