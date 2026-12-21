from engine import *
import sys,hashlib
group=int(sys.argv[1])
llm,runner=start(group)
try:
    model=runner.model
    ids=json.load(open('inputs.json'))
    out=R/('q'+str(group))
    out.mkdir(exist_ok=True)
    captures=[]
    def all_positions(m,args,hidden):
        # Same LM head for every unpadded causal hidden state, before sampling.
        z=m.compute_logits(hidden)
        assert z.ndim==2 and z.shape[1]==50304 and torch.isfinite(z).all()
        captures.append(z.detach().cpu())
    h=model.register_forward_hook(all_positions)
    with (out/'rows.jsonl').open('w') as log:
        for i,x in enumerate(ids):
            captures.clear()
            generate(llm,x[:-1],1)
            assert len(captures)==1 and len(captures[0])==len(x)-1
            z=captures[0]
            f=out/(str(i)+'.pt')
            torch.save(z,f)
            print(json.dumps(dict(doc=i,ids=x,dtype=str(z.dtype),shape=list(z.shape),sha256=hashlib.sha256(f.read_bytes()).hexdigest())),file=log,flush=True)
    h.remove()
    greedy=[]
    for i,x in enumerate(ids):
        y=generate(llm,x[:min(24,len(x)-1)],24)
        greedy.append(dict(doc=i,prompt=x[:24],tokens=y))
    (out/'greedy.json').write_text(json.dumps(greedy))
    print('PASS',group,model.grouped_calls)
finally:close(llm)
