 import functools,observe
 engine=llm.llm_engine
 try:
  for spec in os.getenv('CASES','base:base direct:direct direct:base').split():
   arm,schedule=spec.split(':')
   tag=arm+'_'+schedule
   req,steps=json.load(open(schedule+'.json'))
   print(tag,llm.apply_model(functools.partial(observe.install,arm=arm,tag=tag,schedule=schedule)),flush=True)
   got={}
   for h,(add,expect) in enumerate(steps):
    for k in add:
     p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=len(req[k]['ids']),detokenize=False)
     engine.add_request(k,dict(prompt_token_ids=req[k]['prompt']),p)
    z=engine.step()
    actual={r.request_id:list(r.outputs[0].token_ids) for r in z if r.outputs[0].token_ids}
    assert {k:len(v)-1 for k,v in actual.items()}==expect,(h,actual.keys(),expect)
    got.update(actual)
    if h%100==0:print(h,len(got),flush=True)
   assert not engine.has_unfinished_requests()
   json.dump(got,open(tag+'.json','w'))
   print('REPLAY',tag,len(got),[k for k in got if got[k]!=req[k]['ids']],flush=True)
 finally:
  engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
