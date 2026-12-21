from weights import *
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
from vllm import _custom_ops as ops
from moelab_grouped.kernels import grouped
for i in (0,7,15):
    g,a,b=weights(i)
    for t in (5,17,65):
        c=torch.load(f'raw/capture{t}.pt',weights_only=True,map_location='cuda')[i]
        x,r,y=c['x'],c['router'],c['y']
        p=route(r,8)
        rw,ids,_=fused_topk(x,r,8,False)
        print(i,t,'id_diff',int((ids.flatten()!=p.expert_id).sum()),'rw_max',float((rw.flatten()-p.routing_weight).abs().max()))
        bk=32 if t>64 else 64
        gu=grouped(x[p.token_id[p.permutation]],a,p,bk).bfloat16()
        act=F.silu(gu[:,:1024])*gu[:,1024:]
        native=torch.empty_like(act)
        torch.ops._C.silu_and_mul(native,gu)
        for aux in [act,native]:
            down=grouped(aux,b,p,bk)[p.inverse_permutation]
            for w in [p.routing_weight,rw.flatten()]:
                h=(down*w[:,None]).bfloat16().view(t,8,-1)
                z=h.float().sum(1).bfloat16()
                zn=torch.empty_like(z)
                ops.moe_sum(h,zn)
                print('act_native',aux is native,'rw_native',w is not p.routing_weight,'delta',int((z!=y).sum()),int((zn!=y).sum()),float((zn-y).abs().max()))
