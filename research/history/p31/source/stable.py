"""Opt-in P30 strided batched decode. P28 fallback for unverified shapes."""
import os,torch
from contextvars import ContextVar
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
lengths=ContextVar('lengths',default=())
enabled=os.environ.get('P30_MODE')=='bmm'
verify=os.environ.get('P30_VERIFY')=='1'
probe=None
counts={}
mixed=os.environ.get('P31') in ('mixed','expert')
from functools import lru_cache
@lru_cache(maxsize=256)
def groups(sizes):
 # Never move attention rows or merge a prefill GEMM into another request.
 parts=[]
 cursor=0
 for n in sizes:
  if n==1 and parts and parts[-1][2]:
   parts[-1]=(parts[-1][0],cursor+1,True)
  else:parts.append((cursor,cursor+n,n==1))
  cursor+=n
 return parts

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
 if mixed and len(sizes)<len(x) and x.is_contiguous() and x.dtype==w.dtype==torch.bfloat16 and w.shape in ((2052,2048),(6148,2048),(64,2048)):
  pieces=[]
  for start,end,single in groups(sizes):
   u=x[start:end]
   if single and 2<=end-start<=8:
    key=('mixed',n,end-start)
    if key not in counts:
     print('P31 grouped',key,flush=True)
     counts[key]=0
    counts[key]+=1
    pieces.append(batch(u,w,n))
   else:pieces.append(fn(u,orig))
  return torch.cat(pieces)
 return torch.cat([fn(t,orig) for t in x.split(sizes)])
def stats(m):
 return {str(k):v for k,v in counts.items()}
def install(m):
 if hasattr(m,'stable28'):return
 m.stable28=True
 if os.environ.get("P31","bmm")!="bmm":
  # v0.11.0 captures by dummy runs without calling _prepare_inputs.
  dummy=GPUModelRunner._dummy_run
  def capture(self,num_tokens,*a,**kw):
   decode=kw.get("uniform_decode",False)
   if decode:assert 1<=num_tokens<=8
   key=lengths.set((1,)*num_tokens if decode else ())
   try:return dummy(self,num_tokens,*a,**kw)
   finally:lengths.reset(key)
  GPUModelRunner._dummy_run=capture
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
   if enabled and (mixed or len(lengths.get())==len(x)):return linear(x,gate.weight),None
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
