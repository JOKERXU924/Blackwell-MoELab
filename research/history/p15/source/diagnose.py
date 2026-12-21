from engine import *
import sys
g=int(sys.argv[1])
llm,r=start(g)
try:
    vals=[]
    def top(m,args,y):
        assert y.ndim==2 and y.size(0)==1 and torch.isfinite(y).all()
        vals.append(y.detach().clone())
    h=r.model.logits_processor.register_forward_hook(top)
    output=[]
    for row in json.load(open(R/('q'+str(g))/'greedy.json')):
        vals.clear()
        ids=generate(llm,row['prompt'],24)
        assert ids==row['tokens']
        z=torch.cat(vals).float()
        assert z.shape==(24,50304) and z.argmax(1).tolist()==ids
        v,i=z.topk(2)
        output.append(dict(doc=row['doc'],ids=i.tolist(),scores=v.tolist(),gap=(v[:,0]-v[:,1]).tolist()))
    h.remove()
    (R/('q'+str(g))/'top2.json').write_text(json.dumps(output))
    print('PASS')
finally:close(llm)
