"""Export each audited position without the multi-GB raw KV cache."""
from pathlib import Path
import torch,json
torch.set_num_threads(1)
fork=json.load(open('fork.json'))
for tag in ['stable_base','stable_direct']:
 req=json.load(open(tag.split('_')[1]+'.json'))[0]
 ids=json.load(open(tag+'.json'))
 saved={}
 for k,i in fork.items():
  n=len(req[k]['prompt'])+i-1
  d=torch.load(Path(tag)/f'0_{k}_{n}.pt',map_location='cpu',weights_only=True)
  assert d['start']==n and d['logits'].argmax().item()==ids[k][i]
  saved[k]={key:d[key] for key in ('logits','routes','keys','total','start')}
 torch.save(saved,tag+'.pt')
