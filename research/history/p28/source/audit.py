from pathlib import Path
import json,csv,torch,sys
torch.set_num_threads(1)
fork=json.load(open("fork.json"))
def get(k,tag):
 req=json.load(open(tag.split('_')[1]+'.json'))[0][k]
 n=len(req['prompt'])+fork[k]-1
 v=torch.load(Path(tag)/f'0_{k}_{n}.pt',map_location='cpu',weights_only=True)
 assert v['start']==n and v['past'].size(1)==n+1
 assert torch.isfinite(v['logits']).all()
 return {name:v[name] for name in ('logits','routes','keys','total','start')}
def output(tag):return json.load(open(tag+'.json'))
def original(arm):return {k:r['ids'] for k,r in json.load(open(arm+'.json'))[0].items()}
def diff(a,b):
 assert len(a)==len(b)==150
 return {k:next(i for i,(u,v) in enumerate(zip(a[k],b[k])) if u!=v) for k in a if a[k]!=b[k]}
a,b=original('base'),original('direct')
assert a==output('base_base')==output('direct_base') and b==output('direct_direct')
assert diff(a,b)==fork
tags=['base_base','direct_base','direct_direct']+sys.argv[1:]
for tag in tags:
 pred=output(tag)
 assert all(get(k,tag)['logits'].argmax().item()==pred[k][pos] for k,pos in fork.items())
 print(tag,'changed before original fork',sum(pred[k][:pos]!=a[k][:pos] for k,pos in fork.items()))
 torch.save({k:get(k,tag) for k in fork},tag+'.pt')
if len(tags)>3:
 torch.save({k:get(k,"teacher_solo") for k in fork},"teacher_solo.pt")
 for k in fork:
  for tag in ("teacher_base","teacher_direct","teacher_solo"):
   assert output(tag)[k][:fork[k]]==a[k][:fork[k]]
 x,y=map(output,tags[-2:])
 print('fixed schedule changes',diff(x,y))
 print('fixed vs historical baselines',len(diff(x,a)),len(diff(y,b)))
