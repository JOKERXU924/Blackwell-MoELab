import stable
import json,torch,functools,parity
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.forward_context import get_forward_context
from moelab_ep import owner
from pathlib import Path
def install(m,arm,tag,schedule):
 rank=parity.install(m)
 m.pool.direct=arm!='base'
 if arm in ("stable","teacher"):stable.install(m)
 m.pool.fast_calls=0
 for l in m.model.layers:l.self_attn.local_norm=m.pool.direct
 req,steps=json.load(open(schedule+'.json'))
 fork=json.load(open('fork.json'))
 root=Path(tag)
 root.mkdir(exist_ok=True)
 if hasattr(m,'watch'):
  for h in m.watch:h.remove()
 m.watch=[]
 state={}
 if arm=="stable" and rank==0:
  seen=set()
  def probe(key,y,z):
   t=tuple(stable.lengths.get())
   if (key,t) in seen:return
   seen.add((key,t))
   with open(tag+".probe","a") as f:print(json.dumps([key,t,int((y!=z).sum()),float((y-z).abs().max())]),file=f)
  stable.probe=probe
 if not hasattr(GPUModelRunner,"oldprep"):GPUModelRunner.oldprep=GPUModelRunner._prepare_inputs
 def prep(self,z,*a,**kw):
  out=self.oldprep(z,*a,**kw)
  keys=self.input_batch.req_ids
  assert all(k in req for k in keys),keys
  state.clear()
  state.update(keys=list(keys),active=[],routes=[],kv=[],att=[],past=[],proj=[])
  l=0
  for i,k in enumerate(keys):
   n=z.num_scheduled_tokens[k]
   start=int(self.input_batch.num_computed_tokens_cpu[i])
   if k in fork and start<len(req[k]['prompt'])+fork[k]:
    state['active'].append((k,i,l,l+n,start,start+n==len(req[k]['prompt'])+fork[k]))
   l+=n
  state['total']=l
  return out
 GPUModelRunner._prepare_inputs=prep
 if not hasattr(owner,'orig'):owner.orig=owner.fused_topk
 def top(*args,**kw):
  a,b,c=owner.orig(*args,**kw)
  if state['active']:state['routes'].append(torch.cat([b.float(),a.float()],1))
  return a,b,c
 owner.fused_topk=top
 def attention(mod,args,out):
  if not state['active']:return
  ctx=get_forward_context()
  meta=ctx.attn_metadata
  if isinstance(meta,dict):meta=meta[mod.layer_name]
  cache=mod.kv_cache[0]
  slots=meta.slot_mapping[:state['total']]
  def get(s):return cache[:,s//16,s%16].transpose(0,1).flatten(2)
  state['kv'].append(get(slots))
  state['proj'].append(torch.stack([args[1],args[2]],1).reshape(len(slots),2,-1))
  state['att'].append(out.clone().flatten(1))
  for k,i,l,r,start,end in state['active']:
   if end:
    p=torch.arange(start+r-l,device=slots.device)
    ids=meta.block_table[i,p//16]*16+p%16
    state['past'].append((k,get(ids)))
 for layer in m.model.layers:m.watch.append(layer.self_attn.attn.register_forward_hook(attention))
 if not hasattr(m,'orig_logits'):m.orig_logits=m.compute_logits
 def logits(x,*a,**kw):
  y=m.orig_logits(x,*a,**kw)
  if state['active']:
   for k,i,l,r,start,end in state['active']:
    data={key:torch.stack([v[l:r] for v in state[key]]).cpu() for key in ['kv','routes','proj','att']}
    assert torch.equal(data.pop('proj'),data['kv']),('cache write',rank,k)
    data.update(start=start,total=state['total'],keys=state['keys'])
    if end:
     data.update(logits=y[i].clone().cpu(),past=torch.stack([v for key,v in state['past'] if key==k]).cpu())
    torch.save(data,root/f'{rank}_{k}_{start}.pt')
    if arm=="teacher" and not end:
     pos=start+r-l-len(req[k]["prompt"])
     if pos>=0:
      y[i].fill_(float("-inf"))
      y[i,req[k]["ids"][pos]]=0
  return y
 m.compute_logits=logits
 return rank
