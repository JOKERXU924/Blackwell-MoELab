import torch,json,os
from vllm.distributed.parallel_state import get_tp_group
def start(m,tag):
 rank=get_tp_group().rank_in_group
 if not hasattr(m,'original31'):
  m.original31=m.compute_logits
  replay=torch.cuda.CUDAGraph.replay
  def count(g):
   r=replay(g)
   m.replayed+=1
   return r
  torch.cuda.CUDAGraph.replay=count
 m.replayed=0
 m.rows=[]
 if rank==0:
  m.file31=open(tag+'.f32','xb')
  def logits(x,*a,**kw):
   y=m.original31(x,*a,**kw)
   assert y.size(1)==50304
   m.rows.append(len(y))
   y.detach().float().cpu().numpy().tofile(m.file31)
   return y
  m.compute_logits=logits
 return rank
def finish(m):
 import stable
 if get_tp_group().rank_in_group==0:m.file31.close()
 return dict(replay=m.replayed,steps=m.rows,counters=stable.stats(m))
