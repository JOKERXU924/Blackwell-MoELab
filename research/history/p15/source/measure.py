from engine import *
import sys,statistics
g=int(sys.argv[1])
prefix='m'+str(g)
clock=time.perf_counter_ns
sync=torch.cuda.synchronize
def mem():
    sync()
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
def inventory(model,run):
    z=dict(expert=0,scale=0,unquantized=0,other_buffers=0,kv=0)
    for n,w in model.named_parameters():
        is_expert=n.endswith(('.experts.w13_weight','.experts.w2_weight'))
        if is_expert:assert not g and w.dtype==torch.bfloat16
        z['expert' if is_expert else 'unquantized']+=w.nbytes
    for n,w in model.named_buffers():
        if n.endswith(('.mlp.w13','.mlp.w2')):
            assert g and w.dtype==torch.float8_e4m3fn
            z['expert']+=w.nbytes
        elif n.endswith(('.mlp.w13s','.mlp.w2s')):
            assert g and w.dtype==torch.float32
            z['scale']+=w.nbytes
        else:z['other_buffers']+=w.nbytes
    for k in run.kv_caches:
        assert k.dtype==torch.bfloat16
        z['kv']+=k.nbytes
    assert z['kv']==cfg['kv_blocks']*2097152 and z['expert']==6442450944*(1 if g else 2)
    assert z['scale']==(6442450944//g*4 if g else 0)
    return z
torch.cuda.reset_peak_memory_stats()
llm,runner=start(g)
try:
    engine=llm.llm_engine
    model=runner.model
    result=dict(pid=os.getpid(),group=g,loaded=mem(),inventory=inventory(model,runner))
    print(result,flush=True)
    inputs=(json.load(open('../olmoe.json'))[0]*2)
    rows=[]
    counter=0
    def trial(length,idx):
        global counter
        counter+=1
        p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=cfg['output_tokens'])
        prompt=inputs[:length]
        sync()
        before=clock()
        engine.add_request(str(counter),dict(prompt_token_ids=prompt),p)
        stamps=[]
        tokens=[]
        while engine.has_unfinished_requests():
            step=engine.step()
            sync()
            stamps.append(clock())
            assert len(step)==1
            tokens.append(step[0].outputs[0].token_ids[-1])
        assert len(tokens)==cfg['output_tokens'] and list(step[0].prompt_token_ids)==prompt
        itl=[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])]
        return dict(n=length,round=idx,tokens=tokens,prompt=prompt,epoch=time.time(),prefill_ms=(stamps[0]-before)/1e6,
                    decode_ms=statistics.mean(itl),itl=itl,e2e_ms=(stamps[-1]-before)/1e6)
    for length in cfg['lengths']:
        for j in range(cfg['warmups']):trial(length,-j-1)
    gc.collect()
    torch.cuda.empty_cache()
    result['resident']=mem()
    before=dict(model.grouped_calls)
    for length in cfg['lengths']:
        torch.cuda.reset_peak_memory_stats()
        start_bytes=mem()['allocated']
        for j in range(cfg['repeats']):rows.append(trial(length,j))
        stat=mem()
        stat.update(initial=start_bytes,workspace_upper=stat['peak_allocated']-start_bytes)
        result[str(length)]=stat
    result['delta_calls']={i:x-before[i] for i,x in model.grouped_calls.items()}
    assert len(before)==16 and set(result['delta_calls'].values())=={len(rows)*cfg['output_tokens']}
    result['rows']=rows
    (R/(prefix+'.json')).write_text(json.dumps(result))
    print('PASS',prefix,flush=True)
finally:close(llm)
