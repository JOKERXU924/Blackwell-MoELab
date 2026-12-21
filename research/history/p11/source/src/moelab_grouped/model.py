import os
import torch
from torch import nn
from vllm.model_executor.models.olmoe import OlmoeForCausalLM
from .kernels import execute

class GroupedMLP(nn.Module):
    def __init__(self,orig,i,counts):
        super().__init__()
        self.gate,self.experts=orig.gate,orig.experts
        self.i,self.counts=i,counts
        counts[i]=0
    def forward(self,hidden_states):
        x=hidden_states.view(-1,hidden_states.size(-1))
        r,_=self.gate(x)
        e=self.experts
        if x.dtype!=torch.bfloat16 or x.shape[0]>4096:
            return e(hidden_states=x,router_logits=r).view_as(hidden_states)
        y=execute(x,r,e.w13_weight,e.w2_weight,8)
        self.counts[self.i]+=1
        return y.view_as(hidden_states)

class GroupedOlmoeForCausalLM(OlmoeForCausalLM):
    def __init__(self,*,vllm_config,prefix=""):
        super().__init__(vllm_config=vllm_config,prefix=prefix)
        pc=vllm_config.parallel_config
        c=self.config
        self.grouped_calls={}
        if (pc.world_size!=1 or not vllm_config.model_config.enforce_eager
            or self.quant_config is not None or (c.num_experts,c.num_experts_per_tok,
            c.hidden_act,c.norm_topk_prob,c.hidden_size,c.intermediate_size,c.num_hidden_layers)
            !=(64,8,'silu',False,2048,1024,16)):
            return
        mode=os.environ.get('MOELAB_MODE')
        for i,l in enumerate(self.model.layers):
            if mode=='all' or (mode=='one' and i==0):
                l.mlp=GroupedMLP(l.mlp,i,self.grouped_calls)
