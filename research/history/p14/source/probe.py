"""Isolated greedy BF16 comparisons. Only compare through first divergence."""
from pathlib import Path
import torch,json
torch.set_num_threads(1)
R=Path('raw')
limit=json.load(open('raw/limits.json' if Path('raw/limits.json').exists() else '../p11/limits.json'))['logits']
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def load(mode,temp):
    row=next(x for x in read(R/(mode+'.requests')) if x['name']=='probe_'+temp)
    assert row['ok']
    k=row['key']
    mat=[]
    for role in (['P','D'] if mode.startswith('pd') else ['P']):
        L=len(row['prompt'])+int(role=='D')
        steps=[x['computed'][k] for x in read(R/(mode+'-'+role+'.jsonl')) if x['event']=='step' and k in x['computed']]
        fs=sorted((R/'logits').glob(mode+'-'+temp+'-'+role+'-*.pt'))
        samples=[x['t'] for x in read(R/(mode+'-'+role+'.jsonl')) if x['event']=='sample' and k in x['keys']]
        assert len(samples)==len(steps)
        # One async placeholder can finish after the capture marker closes.
        if mode.startswith('room') and len(fs)+1==len(steps):
            assert steps[-1]==L+8
            steps=steps[:-1]
        assert len(fs)==len(steps),(mode,temp,role,len(fs),steps)
        for i,f in enumerate(fs):
            timestamp=int(f.stem.split('-')[-1])
            assert (samples[i-1] if i else 0)<timestamp<=samples[i]
        for f,n in zip(fs,steps):
            if n<L:continue
            a=torch.load(f,weights_only=True,map_location='cpu').reshape(-1).float()
            assert len(a)==50304 and torch.isfinite(a).all()
            mat.append(a)
    y=torch.stack(mat[:8])
    assert len(y)==8 and y.argmax(1).tolist()==row['ids'],mode
    return y
for m,b in [('pdcombo','pdcache'),('pdcache','pdchunk'),('pdchunk','medium'),('pdcache','cache128'),('room','roomnative'),('cache128','medium'),('medium','ref'),('small','ref')]:
    if not all((R/(x+'.requests')).exists() for x in [m,b]):continue
    for temp in ['cold','hot']:
        a,y=[load(x,temp) for x in [m,b]]
        mismatch=(a.argmax(1)!=y.argmax(1)).nonzero()
        n=int(mismatch[0])+1 if len(mismatch) else 8
        dif=(a-y)[:n]
        ma=dif.abs().max().item()
        rel=(dif.norm(dim=1)/y[:n].norm(dim=1)).max().item()
        cos=torch.nn.functional.cosine_similarity(a[:n].double(),y[:n].double()).min().item()
        ok=not len(mismatch) and ma<=limit['max_abs'] and rel<=limit['relative_l2'] and cos>=limit['cos_min']
        print(json.dumps(dict(mode=m,ref=b,cache=temp,steps=n,step_max=dif.abs().amax(1).tolist(),token_match=not len(mismatch),max_abs=ma,relative_l2=rel,cos_min=cos,ok=ok)))
