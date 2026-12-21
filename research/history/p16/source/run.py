from engine16 import *
from vllm.sampling_params import RequestOutputKind
from collections import Counter
mode=sys.argv[1]
llm,e,c,r=load("mimo_mtp" if mode=="rowmimo_mtp" else mode)
s=c.scheduler
if mode.startswith("row"):
    import rowcheck
    rowcheck.install(r,s,c)
kv=s.kv_cache_manager
pool=kv.block_pool
mgr,=kv.coordinator.single_type_managers
tok=llm.get_tokenizer()
def enc(t):return tok.encode(t,add_special_tokens=False)
rep=enc('A B C D '*20)
tasks={'repeat':(rep,32),'novel':(enc('Explain why liquid water expands on freezing. Include a quantitative example and implications for aquatic life.'),32),'short':(enc('Once upon a time'),64),'long':(enc(' '.join(f'Item {i}: value {i*i}.' for i in range(90)))[:768],8)}
trace=open(R/(mode+'.jsonl'),'w')
def log(**d):print(json.dumps(d),file=trace,flush=True)
def check():
    owners={k:[b.block_id for b in v if not b.is_null] for k,v in mgr.req_to_blocks.items() if v}
    refs=Counter(x for a in owners.values() for x in a)
    assert all(b.ref_cnt==refs[b.block_id] for b in pool.blocks if not b.is_null)
    free=pool.get_num_free_blocks()
    assert free+len(refs)==255,(free,len(refs))
    return dict(owners=owners,free=free,refs=refs)
patch=[]
def hook(obj,name,fn):
    old=getattr(obj,name)
    patch.append((obj,name,old))
    setattr(obj,name,lambda *a,**kw:fn(old,*a,**kw))
def draft(f,x):
    log(offers={k:list(v) for k,v in zip(x.req_ids,x.draft_token_ids)})
    return f(x)
def cache(f,request,*a,**kw):
    z=f(request,*a,**kw)
    log(key=request.request_id,hit=z[1])
    return z
def schedule(f):
    global st,meta,propose
    so=f()
    meta=so
    propose=0
    st=clock()
    return so
def prop(f,*a,**kw):
    global propose
    t=clock()
    z=f(*a,**kw)
    propose=(clock()-t)/1e6
    return z
def sample(f,logits,spec_decode_metadata):
    global saved,t0,t1
    if teacher:
        saved=logits.detach().clone()
        start=next(iter(s.requests.values())).num_output_tokens
        logits=torch.full_like(logits,-torch.inf)
        for i,row in enumerate(logits):row[teacher[start+i]]=0
    t0,t1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t0.record()
    out=f(logits,spec_decode_metadata)
    t1.record()
    return out
def update(f,so,mo):
    wall=(clock()-st)/1e6
    t1.synchronize()
    before=check()
    prior={}
    for k in so.num_scheduled_tokens:
        q=s.requests[k]
        prior[k]=(q,q.num_computed_tokens,q.num_output_tokens,list(mo.sampled_token_ids[mo.req_id_to_index[k]]),list(so.scheduled_spec_decode_tokens.get(k,[])))
    z=f(so,mo)
    rows=[]
    for k,(q,tmp,n,raw,d) in prior.items():
        a=len(raw)-1 if d else 0
        out=list(q.output_token_ids[n:])
        assert a>=0 and raw[:a]==d[:a] and raw[:len(out)]==out
        assert q.num_computed_tokens==tmp-len(d)+a
        if k in s.requests and raw:assert q.num_computed_tokens==q.num_tokens-1
        if teacher:forced.extend(saved[:len(out)].float().cpu().unbind())
        rows.append(dict(key=k,scheduled=so.num_scheduled_tokens[k],draft=d,accepted=a,rollback=len(d)-a,provisional=tmp,computed=q.num_computed_tokens,valid=min(q.num_tokens,q.num_computed_tokens),raw=raw,out=out,status=q.status.name))
    log(rows=rows,pre=before,post=check(),sample_ms=t0.elapsed_time(t1),step_ms=wall,propose_ms=propose)
    return z
def batch(tag,ids,n,b=1,temp=0,seed=0,cancel=False,eos=False,diag=True):
    ys={};times={};finish={}
    torch.cuda.synchronize()
    t=clock()
    for i in range(b):
        k=f'{tag}-{i}'
        ys[k]=[];times[k]=[]
        e.add_request(k,dict(prompt_token_ids=ids),SamplingParams(temperature=temp,seed=seed+i if temp else None,max_tokens=n,ignore_eos=not eos,output_kind=RequestOutputKind.DELTA,detokenize=False))
    j=0
    while e.has_unfinished_requests():
        os_=e.step()
        now=(clock()-t)/1e6
        for o in os_:
            k=o.request_id
            a=o.outputs[0]
            ys[k].extend(a.token_ids)
            if a.token_ids:times[k].append([now,len(a.token_ids)])
            if o.finished:finish[k]=a.finish_reason
        j+=1
        if cancel and j==2:
            e.abort_request([tag+'-0'])
            log(abort=tag,resources=check())
        assert j<1100
    torch.cuda.synchronize()
    ms=(clock()-t)/1e6
    assert not check()['owners']
    for k,y in ys.items():
        if cancel and k.endswith('-0'):continue
        assert len(y)==n or eos or len(ids)+len(y)==1024,(tag,len(y),finish)
        if teacher:assert y==teacher[:len(y)]
    row=dict(tag=tag,ids=ids,n=n,ys=ys,times=times,finish=finish,ms=ms,seed=seed,temp=temp)
    if diag:log(batch=row)
    return row
teacher=[]
forces={}
try:
    batch('warm',rep,12,diag=False)
    hook(s,'schedule',schedule)
    hook(s,'update_from_output',update)
    hook(s,'update_draft_token_ids',draft)
    hook(kv,'get_computed_blocks',cache)
    hook(r,'_sample',sample)
    hook(r,'propose_draft_token_ids',prop)
    unit=[17,15,21,22,23,24,25,26]
    for name,i in [('full',None),('reject',1),('partial',3),('eos',2),('cut',None)]:
        forced=[]
        teacher=unit*4
        if i:teacher[i]=tok.eos_token_id if name=='eos' else 79
        z=batch(name,unit*8,4 if name=='cut' else 16,eos=name=='eos')
        if name=='eos':assert list(z['finish'].values())==['stop']
        forces[name]=torch.stack(forced)
    teacher=[]
    torch.save(forces,R/(mode+'.pt'))
    batch('boundary',unit*127+[17,15],6)
    if mode.startswith("row"):
        for tag,(ids,n) in tasks.items():batch(tag,ids,n)
        for obj,name,old in patch:setattr(obj,name,old)
        if os.getenv("BENCH_ROWS"):
            with open(R/(mode+'.perf'),'w') as f:
                for tag,(ids,n) in tasks.items():
                    for j in range(4):
                        z=batch(tag,ids,n,1,diag=False)
                        print(json.dumps(dict(z,b=1,j=j)),file=f,flush=True)
        log(final=check())
        print("PASS",mode,flush=True)
        sys.exit(0)
    batch('cancel',rep,16,2,cancel=True)
    if mode.startswith('apc'):assert s.reset_prefix_cache()
    batch('cold',rep,16)
    batch('hot',rep,16)
    for tag,(ids,n) in tasks.items():batch(tag,ids,n)
    if mode.startswith('native'):
        for i in range(32):batch('rng'+str(i),rep,5,16,.8,17000+i*16)
    for obj,name,old in patch:setattr(obj,name,old)
    print('diagnostic done',flush=True)
    with open(R/(mode+'.perf'),'w') as f:
        for tag,(ids,n) in tasks.items():
            if mode.startswith(('group','w8','apc')) and tag not in ('repeat','novel'):continue
            for b in (1,4):
                for j in range(4):
                    z=batch(tag,ids,n,b,diag=False)
                    print(json.dumps(dict(z,b=b,j=j)),file=f,flush=True)
    log(final=check(),peak=torch.cuda.max_memory_allocated(),calls=getattr(r.model,'grouped_calls',{}))
    print('PASS',mode,flush=True)
finally:close(llm)
