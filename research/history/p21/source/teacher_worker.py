import torch,os,hashlib,json
from pathlib import Path
from vllm.distributed.parallel_state import get_tp_group
def install(m):
 out=Path('raw')/('teacher_'+os.environ['TEACH_MODE'])
 ids=json.load(open('evidence/p15/inputs.json'))
 rank=get_tp_group().rank_in_group
 step=0
 import probes
 flush=probes.setup(m,out,rank,os.getenv("PRECISE_O")=="1")
 def save(mod,args,h):
  nonlocal step
  x=ids[step]
  assert h.shape[0]==len(x)-1,(step,h.shape)
  z=mod.compute_logits(h)
  if rank==0:
   assert z.shape==(len(x)-1,50304) and torch.isfinite(z).all()
   target=out/f'{step}.pt'
   torch.save(z.detach().cpu(),target)
   with open(out/'rows.jsonl','a') as f:print(json.dumps(dict(doc=step,ids=x,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),dtype=str(z.dtype),shape=list(z.shape))),file=f)
  flush(step)
  step+=1
 m.register_forward_hook(save)
 return rank,type(m).__name__
