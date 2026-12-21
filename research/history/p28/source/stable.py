"""Eager vLLM 0.11 V1. Preserve each request's own linear reduction shape."""
probe=None
import torch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from contextvars import ContextVar
lengths=ContextVar('lengths',default=())
def split(x):
 sizes=lengths.get()
 if not sizes:return (x,)
 assert sum(sizes)==x.size(0)
 return x.split(sizes)
def linear(x,w):
 if len(lengths.get())<2:return torch.nn.functional.linear(x,w)
 y=torch.cat([torch.nn.functional.linear(t,w) for t in split(x)])
 if probe is not None:probe(str(w.size(0)),y,torch.nn.functional.linear(x,w))
 return y
def install(m):
 if hasattr(m,'stable28'):return
 m.stable28=True
 old=GPUModelRunner._prepare_inputs
 def setup(self,z,*a,**kw):
  out=old(self,z,*a,**kw)
  lengths.set(tuple(z.num_scheduled_tokens[k] for k in self.input_batch.req_ids))
  return out
 GPUModelRunner._prepare_inputs=setup
 for l in m.model.layers:
  gate=l.mlp.gate
  fn=gate.forward
  def route(x,fn=fn):
   if len(lengths.get())<2:return fn(x)
   y=torch.cat([fn(u)[0] for u in split(x)])
   if probe is not None:probe("gate",y,fn(x)[0])
   return y,None
  gate.forward=route
 head=m.lm_head.quant_method
 apply=head.apply
 def lm(layer,x,bias=None):
  if layer is not m.lm_head or len(x)<2:return apply(layer,x,bias=bias)
  return torch.cat([apply(layer,u,bias=bias) for u in x.split(1)])
 head.apply=lm
