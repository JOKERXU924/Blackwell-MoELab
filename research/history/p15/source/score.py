from pathlib import Path
import sys,json,torch,math,hashlib,csv
from tokenizers import Tokenizer
import os
torch.set_num_threads(4)
cfg=json.load(open('limits.json'))
t=Tokenizer.from_file(os.environ['OLMOE']+'/tokenizer.json')
size=t.get_vocab_size()
ids=json.load(open('inputs.json'))
def rows(g):
    d=Path('raw/q'+str(g))
    a=list(map(json.loads,open(d/'rows.jsonl')))
    assert len(a)==len(ids)
    for i,x in enumerate(a):
        file=d/(str(i)+'.pt')
        assert x['ids']==ids[i] and x['doc']==i and hashlib.sha256(file.read_bytes()).hexdigest()==x['sha256']
        v=torch.load(file,map_location='cpu',weights_only=True)
        assert v.shape==(len(ids[i])-1,50304) and torch.isfinite(v).all()
        yield v.double().log_softmax(-1)
def greedy(g):
    return json.load(open('raw/q'+str(g)+'/greedy.json'))
for g in map(int,sys.argv[1:]):
    data=[]
    for i,(a,b) in enumerate(zip(rows(0),rows(g))):
        ix=torch.arange(len(a))
        targets=torch.tensor(ids[i][1:])
        kl=(a.exp()*(a-b)).sum(-1)
        assert torch.isfinite(kl).all() and kl.min()>-1e-10
        for j in range(len(a)):
            data.append(dict(doc=i,position=j,target=int(targets[j]),kl=float(kl[j]),base_nll=-float(a[j,targets[j]]),quant_nll=-float(b[j,targets[j]]),base_top=int(a[j].argmax()),quant_top=int(b[j].argmax())))
    with open('raw/positions'+str(g)+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    n=len(data)
    avg=lambda k:sum(x[k] for x in data)/n
    kl=avg('kl')
    p=math.exp(avg('base_nll'))
    q=math.exp(avg('quant_nll'))
    diff=[]
    for a,b in zip(greedy(0),greedy(g)):
        assert a['prompt']==b['prompt']
        x,y=a['tokens'],b['tokens']
        j=next((j for j in range(len(x)) if x[j]!=y[j]),None)
        text=t.decode(y)
        diff.append(dict(doc=a['doc'],first=None if j is None else j+1,text=text,invalid=sum(i>=size or i<0 for i in y),empty=not text.strip(),suffix_replacement=text.count(chr(65533)),joint_replacement=t.decode(b["prompt"]+y).count(chr(65533)),run8=any(len(set(y[j:j+8]))==1 for j in range(len(y)-7))))
    result=dict(group=g,targets=n,kl=kl,ppl_base=p,ppl_quant=q,ratio=q/p,nonfinite=0,
       top_disagree=sum(x['quant_top']!=x['base_top'] for x in data),invalid_argmax=sum(x['quant_top']>=size for x in data),
       greedy_different=sum(x['first'] is not None for x in diff),goal=kl<=cfg['kl_nats'] and q/p<=cfg['ppl_ratio'])
    print(json.dumps(result),flush=True)
    Path('raw/score'+str(g)+'.json').write_text(json.dumps(dict(summary=result,greedy=diff),ensure_ascii=False,indent=2))
