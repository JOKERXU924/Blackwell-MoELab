import torch,sys,json
from pathlib import Path
from metrics import measure
mode=sys.argv[1]
root=Path('raw')
def load(m,k):return json.loads((root/m/k).read_text())
ref=load('native','tokens.json')
act=load(mode,'tokens.json')
assert ref['prompt']==act['prompt']
steps=[]
for r in range(2):
    a=torch.load(root/'native'/f'logits{r}.pt',weights_only=True)
    b=torch.load(root/mode/f'logits{r}.pt',weights_only=True)
    assert a.shape==b.shape==(4,50304)
    for j,(x,y) in enumerate(zip(a,b)):
        def top(v):
            values,ids=v.float().topk(2)
            return dict(ids=ids.tolist(),gap=float(values[0]-values[1]))
        steps.append(dict(rank=r,step=j,native=top(x),candidate=top(y),error=measure(y,x,'logits')))
        if x.argmax()!=y.argmax():break
    trace=load(mode,f'trace{r}.json')
    if mode!='native_qk':assert trace['counter']>=4
    assert len(trace['layers'])==64
(root/mode/'diff.json').write_text(json.dumps(steps,indent=2))
print(mode,max(x['error']['max_abs'] for x in steps),max(x['error']['relative_l2'] for x in steps))
assert act==ref and len(steps)==8 and all(x['error']['pass'] for x in steps)
