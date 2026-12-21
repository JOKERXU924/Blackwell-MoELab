import torch,os,types
from torch import nn
from vllm.model_executor.models.olmoe import OlmoeForCausalLM
from vllm.distributed.parallel_state import get_tp_group,get_ep_group,get_dp_group
from .owner import Arena,local

def merged_qk(self,q,k):
    # [T,2,local] -> [T,2,2*local], TP concatenation only along last dimension.
    qk=get_tp_group().all_gather(torch.stack((q,k),dim=1),dim=-1)
    q=self.q_norm(qk[:,0].contiguous())
    k=self.k_norm(qk[:,1].contiguous())
    return q.chunk(2,-1)[self.tp_rank],k.chunk(2,-1)[self.tp_rank]

class OwnerMLP(nn.Module):
    def __init__(self,orig,arena,rank,i):
        super().__init__()
        self.gate,self.experts=orig.gate,orig.experts
        self.arena,self.rank,self.i=arena,rank,i
        self.calls=0
    def forward(self,hidden_states):
        x=hidden_states.view(-1,2048)
        r,_=self.gate(x)
        e=self.experts
        part=local(x,r,e.w13_weight,e.w2_weight,self.rank,self.arena)
        self.calls+=1
        if self.i==0 and self.calls in (1,4):
            print('P12 executed',os.environ['P12_MODE'],self.rank,self.calls,x.shape,flush=True)
        if not x.shape[0]:return part.view_as(hidden_states)
        return get_tp_group().all_reduce(part).float().sum(1).bfloat16().view_as(hidden_states)

class EP12OlmoeForCausalLM(OlmoeForCausalLM):
    def __init__(self,*,vllm_config,prefix=''):
        super().__init__(vllm_config=vllm_config,prefix=prefix)
        tp,ep,dp=get_tp_group(),get_ep_group(),get_dp_group()
        assert tp.ranks==ep.ranks==[0,1] and dp.world_size==1
        assert self.quant_config is None
        if not vllm_config.model_config.enforce_eager:
            assert vllm_config.compilation_config.cudagraph_mode.name=="FULL_DECODE_ONLY" and os.getenv("P26_SERVICE")=="stable"
        mode=os.environ['P12_MODE']
        self.pool=Arena(mode in ('reuse','merged'))
        for i,l in enumerate(self.model.layers):
            e=l.mlp.experts
            assert e.ep_size==2 and e.local_num_experts==32 and e.top_k==8 and not e.renormalize
            if mode in ('owner','reuse','merged'):
                l.mlp=OwnerMLP(l.mlp,self.pool,ep.rank_in_group,i)
            if mode in ('merged','native_qk'):
                l.self_attn._apply_qk_norm=types.MethodType(merged_qk,l.self_attn)

    def load_weights(self,weights):
        loaded=super().load_weights(weights)
        mode=os.getenv('P26_SERVICE')
        if mode:
            import parity
            if mode not in ('base','direct','stable'):raise ValueError(mode)
            rank=parity.install(self)
            self.pool.direct=mode!='base'
            if mode=='stable':
                import stable
                stable.install(self)
            self.pool.fast_calls=0
            for l in self.model.layers:l.self_attn.local_norm=self.pool.direct
            print('P26 ready',rank,mode,flush=True)
        return loaded
