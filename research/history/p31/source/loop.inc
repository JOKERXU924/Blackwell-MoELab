 import watch,functools
 engine=llm.llm_engine
 ref=json.load(open('../p28/stable_base.json'))
 try:
  for schedule in ('base','direct'):
   tag=os.environ['P31']+'_'+schedule
   req,steps=json.load(open(schedule+'.json'))
   print(tag,llm.apply_model(functools.partial(watch.start,tag=tag)),flush=True)
   got={}
   for h,(add,expect) in enumerate(steps):
    for k in add:
     p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=len(req[k]['ids']),detokenize=False)
     engine.add_request(k,dict(prompt_token_ids=req[k]['prompt']),p)
    z=engine.step()
    actual={r.request_id:list(r.outputs[0].token_ids) for r in z if r.outputs[0].token_ids}
    assert {k:len(v)-1 for k,v in actual.items()}==expect,(h,actual.keys(),expect)
    got.update(actual)
    if h%200==0:print(h,len(got),flush=True)
   assert not engine.has_unfinished_requests()
   counts=llm.apply_model(watch.finish)
   json.dump(counts,open(tag+'.stats','w'))
   json.dump(got,open(tag+'.json','w'))
   diff=[k for k in got if got[k]!=ref[k]]
   print('REPLAY',tag,len(got),diff,[a['replay'] for a in counts],flush=True)
   assert got==ref and all(bool(a['replay'])==graph for a in counts)
 finally:
  engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
