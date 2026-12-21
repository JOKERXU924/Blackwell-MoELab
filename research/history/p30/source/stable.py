"""Opt-in P30 strided batched decode. P28 fallback for unverified shapes."""
import os,torch
from contextvars import ContextVar
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
lengths=ContextVar('lengths',default=())
enabled=os.environ.get('P30_MODE')=='bmm'
verify=os.environ.get('P30_VERIFY')=='1'
probe=None
counts={}
def prepare(w):
 if enabled and w.shape in ((2048,2048),(6144,2048)):
  return torch.nn.functional.pad(w,(0,0,0,4))
 return w
def batch(x,w,n):
 b=x.shape[0]
 # vLLM 0.11 / SM120, BF16. Do not let the small batch choose a tensor-op GEMM.
 m=5 if b<5 and n in (2048,6144) else b
 u=torch.nn.functional.pad(x,(0,0,0,m-b)) if b<m else x
 z=torch.bmm(u.unsqueeze(1),w.t().expand(m,-1,-1))
 return z[:b,0,:n].contiguous()
def linear(x,w):
 sizes=lengths.get()
 n=w.size(0)
 if n in (2052,6148):n-=4
 orig=w[:n] if n!=w.size(0) else w
 fn=torch.nn.functional.linear
 if len(sizes)<2:return fn(x,orig)
 if not enabled:return torch.cat([fn(t,orig) for t in x.split(sizes)])
 # Pure decode batches are contiguous. Mixed prefill keeps its own original GEMM shape.
 if len(sizes)==x.size(0) and 2<=len(sizes)<=8 and x.is_contiguous() and x.dtype==w.dtype==torch.bfloat16 and w.shape in ((2052,2048),(6148,2048),(64,2048),(25152,2048)):
  out=batch(x,w,n)
  key=(n,len(sizes))
  if key not in counts:
   print('P30 batched',key,flush=True)
   counts[key]=0
  if verify:
   ref=torch.cat([fn(t,orig) for t in x.split(sizes)])
   assert torch.equal(out,ref),(key,(out!=ref).sum(),(out-ref).abs().max())
   counts[key]+=1
  return out
 return torch.cat([fn(t,orig) for t in x.split(sizes)])
def stats(m):
 return {str(k):v for k,v in counts.items()}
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
  assert gate.bias is None
  fn=gate.forward
  def route(x,fn=fn,gate=gate):
   if len(lengths.get())<2:return fn(x)
   if enabled and len(lengths.get())==len(x):return linear(x,gate.weight),None
   return torch.cat([fn(u)[0] for u in x.split(lengths.get())]),None
  gate.forward=route
 head=m.lm_head.quant_method
 apply=head.apply
 def lm(layer,x,bias=None):
  if layer is not m.lm_head or len(x)<2:return apply(layer,x,bias=bias)
  if enabled and len(lengths.get())==len(x) and bias is None:
   token=lengths.set((1,)*len(x))
   try:return linear(x,layer.weight)
   finally:lengths.reset(token)
  return torch.cat([apply(layer,u,bias=bias) for u in x.split(1)])
 head.apply=lm
