"""Single-request differential replay. Run only after paired measurements."""
from engine16 import *
mode=sys.argv[1]
base=mode.split('_')[0]
llm,e,c,r=load(mode)
s=c.scheduler
mgr,=s.kv_cache_manager.coordinator.single_type_managers
raw={m:{x['batch']['tag']:x['batch'] for x in map(json.loads,open(R/(m+'.jsonl'))) if 'batch' in x} for m in [base,mode]}
f=open(R/(mode+'.probe'),'w')
def emit(**kw):print(json.dumps(kw),file=f,flush=True)
original=r._sample
def capture(logits,spec_decode_metadata):
    global block
    block=logits.clone()
    return original(logits,spec_decode_metadata)
r._sample=capture
def save(name):
    def save_tensor(mod,args,out):
        if type(out)==tuple:out=out[0]
        buf[name]=out.detach().clone()
    return save_tensor
if base!='mimo':
    for i,l in enumerate(r.model.model.layers):
        for n,m in [('qkv',l.self_attn.qkv_proj),('att',l.self_attn),('gate',l.mlp.gate),('mlp',l.mlp)]:
            m.register_forward_hook(save(str(i)+'/'+n))
old=c.post_step
def complete(executed):
    old(executed)
    for q in s.requests.values():
        if path=='noDraft' or path=='guard' and q.num_computed_tokens+1+4>=1024:
            q.spec_token_ids=[]
c.post_step=complete
def replay(k):
    global buf
    x=raw[base][k]
    e.add_request(k,dict(prompt_token_ids=x['ids']),SamplingParams(temperature=0,ignore_eos=True,max_tokens=x['n'],detokenize=False))
    frames=[];tokens=[];poison=0
    while e.has_unfinished_requests():
        buf={}
        z=e.step()[0].outputs[0].token_ids
        count=len(z)-len(tokens)
        for j in range(count):
            frames.append((block[j].cpu(),{n:t[-len(block)+j].cpu().float() for n,t in buf.items()},len(block)))
        tokens=list(z)
        if path=='poison' and k in s.requests and len(block)>count:
            q=s.requests[k]
            for pos in range(q.num_computed_tokens,q.num_computed_tokens+len(block)-count):
                b=mgr.req_to_blocks[k][pos//16].block_id
                for cache in r.kv_caches:
                    assert cache.shape[:3]==(2,256,16),cache.shape
                    cache[:,b,pos%16].fill_(float('nan'))
                poison+=1
    return tokens,frames,poison
def gap(x):
    a,b=x.float().topk(2)
    return [b.tolist(),a.tolist(),float(a[0]-a[1])]
try:
    for k in ['boundary','short','repeat','novel','long']:
        for path in (['noDraft','spec'] if base=='mimo' else ['noDraft','spec','guard','poison']):
            ids,Z,n=replay(k)
            assert all(torch.isfinite(x).all() for x,_,_ in Z)
            if path=='noDraft':
                A,Y=ids,Z
            if path=='spec':B,H=ids,Z
            ref=raw[base if path in ('noDraft','guard') else mode][k]['ys'][k+'-0']
            emit(tag=k,path=path,matches_saved=ids==ref,ids=ids,poison=n)
            if path=='poison':assert ids==B and all(torch.equal(x[0],y[0]) for x,y in zip(Z,H))
            if path=='noDraft':continue
            first=False
            for i,(a,b) in enumerate(zip(A,ids)):
                x,F,l=Y[i];y,G,h=Z[i]
                if (not first and not torch.equal(x,y)) or a!=b or h>1 and path=='spec':
                    changed=[name for name in F if not torch.equal(F[name],G[name])]
                    switches=[name for name in F if name.endswith('gate') and set(F[name].topk(8).indices.tolist())!=set(G[name].topk(8).indices.tolist())]
                    emit(tag=k,path=path,index=i,rows=[l,h],diff=a!=b,base=gap(x),candidate=gap(y),absmax=float((x-y).abs().max()),first_hidden=changed[:1],gate_top8=switches)
                    first=True
                if a!=b:break
    print('PASS',mode)
finally:close(llm)
