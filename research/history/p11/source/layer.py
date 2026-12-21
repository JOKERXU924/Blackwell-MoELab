from weights import weights,torch,json,F,measure,execute,route
def reference(x,r,w13,w2,k):
    # Independent route selection, with explicit tie priority, then expert-by-expert FP32.
    z=r.float().clone()
    probs=z.softmax(-1)
    ids=[]
    for _ in range(k):
        col=z.argmax(-1,keepdim=True)
        ids.append(col)
        z.scatter_(1,col,-torch.inf)
    ids=torch.cat(ids,1)
    weights=probs.gather(1,ids)
    t,d=x.shape
    stages={}
    full=torch.zeros(t,d,device='cuda')
    for expert in range(w2.shape[0]):
        ti,slot=torch.where(ids==expert)
        if not len(ti):continue
        a=x[ti].float()
        g,u=w13[expert].float().chunk(2)
        gate=F.linear(a,g)
        up=F.linear(a,u)
        act=F.silu(gate)*up
        down=F.linear(act,w2[expert].float())
        val=down*weights[ti,slot,None]
        full[ti]+=val
        for name,v in dict(permute=a,gate=gate,up=up,swiglu=act,down=down,weighted=val).items():
            if name not in stages:stages[name]=torch.empty(t*k,v.size(-1),device='cuda')
            stages[name][ti*k+slot]=v
    stages['combine']=full
    return ids,weights,stages

log=open('raw/stages.jsonl','w')
failed=[]
def check(name,x,r,w13,w2,k,native=None,router_ref=None):
    t,d=x.shape
    y,p,stages=execute(x,r,w13,w2,k,True)
    ids,rw,ref=reference(x,r,w13,w2,k)
    idx=torch.arange(k*t,device='cuda')
    assert torch.equal(p.token_id*k+p.topk_slot,idx) and not p.owner_rank.any()
    assert torch.equal(p.permutation[p.inverse_permutation],idx)
    assert torch.equal(p.inverse_permutation[p.permutation],idx)
    assert torch.equal(p.expert_id,ids.flatten())
    ordered=p.expert_id[p.permutation]
    assert (ordered[1:]>=ordered[:-1]).all()
    assert torch.equal(p.counts,torch.bincount(ids.flatten(),minlength=len(w2)).int())
    err={a:measure(b,ref[a],'layer' if a=='combine' else 'stage') for a,b in stages.items()}
    err['routing_weight']=measure(p.routing_weight,rw.flatten(),'routing_weight')
    if native is not None:
        err['native']=measure(y,native,'layer')
        err['router']=measure(r,router_ref,'stage')
    else:err['fixture']=measure(y,ref['combine'],'fixture')
    bad=[key for key,v in err.items() if not v['pass']]
    if bad:failed.append((name,bad))
    print(name,bad,err['combine']['relative_l2'],err.get('native',{}).get('relative_l2'),flush=True)
    print(json.dumps(dict(case=name,t=t,k=k,counts=p.counts.tolist(),errors=err,
        branch={f:getattr(p,f).tolist() for f in ('token_id','topk_slot','expert_id','owner_rank','routing_weight','permutation','inverse_permutation')})),file=log,flush=True)

def random(*s):return (torch.randn(*s,device='cuda')*.08).bfloat16()
for t,k,e,d,h in [(1,1,7,79,65),(17,3,7,79,65),(33,1,64,128,128),(17,8,64,128,128),(5,5,5,33,17)]:
    x=random(t,d*2)[:,::2]
    w13=random(e,d,2*h).transpose(1,2)
    w2=random(e,h,d).transpose(1,2)
    r=random(t,e*2)[:,::2]
    if t==33:r[:,0]=20
    if k==e:r.zero_()
    check(f'fixture-{t}-{k}',x,r,w13,w2,k)
    assert execute(x[:0],r[:0],w13,w2,k).shape==(0,d)
for i in (0,7,15):
    gate,w13,w2=weights(i)
    for t in (5,17,65):
        c=torch.load(f'raw/capture{t}.pt',weights_only=True,map_location='cuda')[i]
        x=c['x']
        assert x.shape==(t,2048)
        projected=F.linear(x,gate)
        assert measure(projected,c["router"],"stage")["pass"]
        assert torch.equal(route(projected,8,x).expert_id,route(c["router"],8,x).expert_id)
        check(f'real-{i}-{t}',x,projected,w13,w2,8,c['y'],F.linear(x.float(),gate.float()))
assert not failed,failed
print('PASS')
