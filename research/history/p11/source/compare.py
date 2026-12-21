import torch,json,sys
from pathlib import Path
from metrics import measure
raw=Path('raw')
mode=sys.argv[1]
def read(name):return torch.load(raw/(name+'.pt'),weights_only=True,map_location='cpu')
m=json.load(open(raw/(mode+'.json')))
assert m['model']=='GroupedOlmoeForCausalLM'
assert set(map(int,m['calls']))==set(range(1 if mode=='one' else 16))
assert min(m['calls'].values())>=32
a,b=read('native'),read(mode)
assert len(a)==len(b)==4
def top(x):
    v,i=x.float().topk(2)
    return dict(ids=i.tolist(),values=v.tolist(),gap=float(v[0]-v[1]))
deltas=[]
first=[]
for ref,new in zip(a,b):
    assert ref['prompt']==new['prompt'] and ref['ids']==new['ids']
    assert ref['logits'].shape==new['logits'].shape==(8,50304)
    divergence=None
    for step,(x,y) in enumerate(zip(ref['logits'],new['logits'])):
        entry=dict(length=len(ref['prompt']),step=step,native=top(x),custom=top(y),
            metrics=measure(y,x,'logits'),same=int(x.argmax())==int(y.argmax()))
        deltas.append(entry)
        if not entry['same'] and divergence is None:divergence=entry
    if divergence:first.append(divergence)
(raw/(mode+'_diff.json')).write_text(json.dumps(dict(first=first,steps=deltas),indent=2))
bad=[(x['length'],x['step']) for x in deltas if not x['metrics']['pass']]
print(mode,'max_abs',max(x['metrics']['max_abs'] for x in deltas),'max_rel',max(x['metrics']['relative_l2'] for x in deltas),'bad',bad,'first',first)
assert not bad and not first
print('PASS')
