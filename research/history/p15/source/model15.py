"""OLMoE 0.11.0 eager TP1 only. Allocate FP8 buffers directly."""
import os,re,torch
from torch import nn
from vllm.model_executor.models import olmoe as v
import quant,w8

class Experts(nn.Module):
    def __init__(self,index,counts):
        super().__init__()
        self.gate=v.ReplicatedLinear(2048,64,bias=False,quant_config=None)
        self.g=int(os.environ['W8_GROUP'])
        self.i,self.counts=index,counts
        counts[index]=0
        for name,k in [('w13',2048),('w2',1024)]:
            self.register_buffer(name,torch.empty(64,2048,k,dtype=quant.FP8))
            self.register_buffer(name+'s',torch.empty(64,2048,k//self.g,dtype=torch.float32))
    def store(self,i,part,w):
        assert w.dtype==torch.bfloat16
        if part=='down':
            dst,sc=self.w2[i],self.w2s[i]
        else:
            a=0 if part=='gate' else 1024
            dst,sc=self.w13[i,a:a+1024],self.w13s[i,a:a+1024]
        assert dst.shape==w.shape
        q,s=quant.encode(w.to(dst.device),self.g)
        dst.copy_(q)
        sc.copy_(s)
    def forward(self,hidden_states):
        x=hidden_states.view(-1,2048)
        assert x.dtype==torch.bfloat16 and len(x)<=1024
        r=self.gate(x)[0]
        y=w8.execute(x,r,(self.w13,self.w13s,self.g),(self.w2,self.w2s,self.g),8)
        self.counts[self.i]+=1
        return y.view_as(hidden_states)

class Decoder(v.OlmoeDecoderLayer):
    def __init__(self,c,cache,prefix,counts):
        nn.Module.__init__(self)
        self.hidden_size=c.hidden_size
        self.self_attn=v.OlmoeAttention(hidden_size=c.hidden_size,num_heads=c.num_attention_heads,
            num_kv_heads=c.num_key_value_heads,rope_theta=c.rope_theta,rope_scaling=c.rope_scaling,
            max_position_embeddings=c.max_position_embeddings,cache_config=cache,quant_config=None,
            prefix=prefix+'.self_attn')
        self.mlp=Experts(int(prefix.split('.')[-1]),counts)
        self.input_layernorm=v.RMSNorm(2048,eps=1e-5)
        self.post_attention_layernorm=v.RMSNorm(2048,eps=1e-5)

class Body(v.OlmoeModel):
    def __init__(self,vc,prefix,counts):
        nn.Module.__init__(self)
        self.do_not_compile=True  # eager-only OlmoeModel decorator contract
        c=self.config=vc.model_config.hf_config
        self.vocab_size=c.vocab_size
        self.embed_tokens=v.VocabParallelEmbedding(c.vocab_size,c.hidden_size)
        self.start_layer,self.end_layer,self.layers=v.make_layers(c.num_hidden_layers,
            lambda prefix:Decoder(c,vc.cache_config,prefix,counts),prefix=prefix+'.layers')
        self.norm=v.RMSNorm(2048,eps=1e-5)
        self.make_empty_intermediate_tensors=v.make_empty_intermediate_tensors_factory(
            ['hidden_states','residual'],2048)

class W8OlmoeForCausalLM(v.OlmoeForCausalLM):
    def __init__(self,*,vllm_config,prefix=''):
        nn.Module.__init__(self)
        vc=vllm_config
        self.do_not_compile=True  # eager-only OlmoeModel decorator contract
        c=self.config=vc.model_config.hf_config
        self.quant_config=vc.quant_config
        assert vc.parallel_config.world_size==1 and vc.model_config.enforce_eager and vc.quant_config is None
        assert (c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.num_experts,c.num_experts_per_tok,
            c.hidden_act,c.norm_topk_prob)==(2048,1024,16,64,8,'silu',False)
        self.grouped_calls={}
        self.model=Body(vc,v.maybe_prefix(prefix,'model'),self.grouped_calls)
        self.lm_head=v.ParallelLMHead(c.vocab_size,2048,quant_config=None,prefix=v.maybe_prefix(prefix,'lm_head'))
        self.logits_processor=v.LogitsProcessor(c.vocab_size)
        self.make_empty_intermediate_tensors=self.model.make_empty_intermediate_tensors
    def load_weights(self,weights):
        seen=set()
        def rest():
            for name,w in weights:
                m=re.fullmatch(r'model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight',name)
                if not m:
                    yield name,w
                    continue
                l,i,part=m.groups()
                key=int(l),int(i),part
                assert key not in seen
                self.model.layers[int(l)].mlp.store(int(i),part,w)
                seen.add(key)
        loaded=super().load_weights(rest())
        assert len(seen)==16*64*3,len(seen)
        return loaded
