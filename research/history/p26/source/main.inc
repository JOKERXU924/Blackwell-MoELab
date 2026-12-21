 import time,functools,switch,csv
 expected=json.load(open('expected.json'))
 arms=['base','norm','direct']
 def flip(a,verify=False):print(a,verify,llm.apply_model(functools.partial(switch.arm,mode=a,verify=verify)),flush=True)
 engine=llm.llm_engine
 def call(i):
  p=SamplingParams(temperature=0,ignore_eos=True,max_tokens=16,detokenize=False)
  start=time.perf_counter_ns()
  engine.add_request(str(start),dict(prompt_token_ids=ids[i][:-1]),p)
  times=[]
  while engine.has_unfinished_requests():
   z=engine.step()
   if z:times.append(time.perf_counter_ns())
  assert len(times)==16 and list(z[0].outputs[0].token_ids)==expected[i]
  return [(times[0]-start)/1e6,(times[-1]-times[0])/15e6,(times[-1]-start)/1e6]
 try:
  passed=[]
  for a in arms:
   flip(a,True)
   for i in range(16):call(i)
   rows=list(map(json.loads,open('raw/'+a+'.jsonl')))
   counts=llm.apply_model(switch.stats)
   print(a,counts,len(rows),max(x['maxabs'] for x in rows),flush=True)
   assert sum(x['n'] for x in rows if x['kind']=='teacher')==846 and len(rows)==272
   assert a!='direct' or counts==[3840,3840]
   assert not any(x['bad'] or x['diff'] for x in rows)
   passed.append(a)
  with open('raw/bench.csv','x') as f:
   w=csv.writer(f);w.writerow(['arm','round','doc','ttft','tpot','e2e'])
   for j in range(3):
    for a in passed[j:]+passed[:j]:
     flip(a)
     call(0)
     for i in range(16):w.writerow([a,j,i,*call(i)])
     f.flush()
 finally:
  llm.llm_engine.engine_core.shutdown()
  cleanup_dist_env_and_memory()
