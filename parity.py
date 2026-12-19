import stable
"""Opt-in OLMoE BF16 eager EP2, vLLM 0.11.0, after load, before first request."""
from vllm.distributed.parallel_state import get_tp_group
import torch
def install(m,full=True):
    from moelab_ep.model import OwnerMLP
    rank=get_tp_group().rank_in_group
    if get_tp_group().world_size!=2 or not all(isinstance(l.mlp,OwnerMLP) for l in m.model.layers):
        raise RuntimeError('requires P21 branch-preserving EP2')
    if hasattr(m,'_p21_full'):
        if m._p21_full!=full:raise RuntimeError('configuration change requires reload')
        return rank
    torch.backends.cuda.matmul.allow_tf32=False
    for l in m.model.layers:
        if full:
            qkv=l.self_attn.qkv_proj
            assert qkv.bias is None and tuple(qkv.weight.shape)==(3072,2048)
            # Each rank stores Qr,Kr,Vr. Rebuild Q0,Q1,K0,K1,V0,V1.
            whole=get_tp_group().all_gather(qkv.weight.detach().view(3,1024,2048),dim=1).reshape(6144,2048).contiguous()
            whole=stable.prepare(whole)
            def project_qkv(x,whole=whole,att=l.self_attn):
                z=stable.linear(x,whole)
                if getattr(att,'local_norm',False):
                    q,k,v=z.chunk(3,-1)
                    def shard(u):return u.chunk(2,-1)[rank]
                    return torch.cat((shard(att.q_norm(q.contiguous())),shard(att.k_norm(k.contiguous())),shard(v)),-1),None
                return z.view(-1,3,2,1024)[:,:,rank,:].reshape(-1,3072).contiguous(),None
            qkv.forward=project_qkv
            att=l.self_attn
            original=att._apply_qk_norm
            def normalize(q,k,att=att,original=original):
                return (q,k) if getattr(att,'local_norm',False) else original(q,k)
            att._apply_qk_norm=normalize
        op=l.self_attn.o_proj
        assert op.bias is None and op.input_is_parallel and op.reduce_results
        weight=get_tp_group().all_gather(op.weight.detach(),dim=-1).contiguous()
        weight=stable.prepare(weight)
        def full_o(x,weight=weight):
            joined=get_tp_group().all_gather(x.contiguous(),dim=-1).contiguous()
            return stable.linear(joined,weight),None
        op.forward=full_o
    m._p21_full=full
    return rank
