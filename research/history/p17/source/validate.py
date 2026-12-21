from pathlib import Path
import json,csv,collections,math,statistics as st
def read(f):return list(csv.DictReader(open(f+'.csv')))
def save(n,a):
 with open(n+'.csv','w') as f:
  w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
checks=[];trace=[]
for root in ['','steady/']:
 p=json.load(open(root+'plan.json'))
 modes=p['modes']+([] if root else ['chunk128'])
 service=read(root+'service')
 requests=list(map(json.loads,open(root+'requests.jsonl')))
 assert len(set(x['key'] for x in requests))==len(requests)
 assert set(m['mode'] for m in service)==set(modes)
 assert len(service)==(6 if root else 20),len(service)
 ref={(x['kind'],x['round'],x['i']):x for x in requests if x['mode']=='single'}
 for a in service:
  m,k=a['mode'],a['kind']
  g=[x for x in requests if x['mode']==m and x['kind']==k]
  o=[x for x in g if x['status']=='ok']
  assert len(g)==int(a['n'])==p['rounds']*len(p['jobs'])
  assert int(a['ok'])+sum(int(a[q]) for q in ['failure','rejected','cancelled'])==len(g)
  assert sum(x['output'] for x in o)==int(a['output'])
  assert len(o)==int(a['ok'])
  if k=='open':
   assert sum(x['good'] for x in g)==int(a['good'])
   assert abs(float(a['goodput'])-int(a['good'])/float(a['seconds']))<.001
  def same(x):
   lookup=(k if k in ['open','closed'] else 'open',x['round'],x['i'])
   return x['ids']==ref[lookup]['ids']
  count=sum(map(same,o))
  late=sum(x['lag']>p['max_lag_ms'] for x in g)
  scheduled=sum(x['ttft']+x['lag']<=350 and x['e2e']+x['lag']<=1300 and x['tpot']<=35 for x in o)
  checks.append(dict(stream=root or 'short',mode=m,kind=k,ok=len(o),same_single=count,not_equal=len(o)-count,lag_over=late,slo_from_plan=scheduled if k=='open' else '',coalesced_events=sum(n>1 for x in g for t,n in x['events'])))
  for r in set(x['run_id'] for x in g):
   trace.append(dict(run_id=r,source=root+'raw/'+m+'.jsonl',fixture=root+'plan.json',summary=root+'rounds.csv'))
 if root:
  W=[x for x in read(root+'window') if x['round']=='pool']
  assert len(W)==6
  for x in W:assert int(x['successful'])+int(x['reject'])+int(x['other_error'])==int(x['arrivals'])==105
 else:
  cold={(x['round'],x['i']):x for x in requests if x['kind']=='cold'}
  same_hot=sum(cold[x['round'],x['i']]['ids']==x['ids'] for x in requests if x['kind']=='hot')
  print('same hot vs cold',same_hot)
for r in read('fp32')+read('fp16')+read('transformers'):
 assert int(r['mismatch'])==0
 src='raw/tf.csv' if r['path']=='tf' else 'raw/'+r['path']+'[1-3].csv'
 trace.append(dict(run_id=r['run_id']+'-'+r['n']+'-'+r['stage'],source=src,fixture='cuda/main.cpp or tf17.py',summary=r['path']+' length '+r['n']))
for r in read('cuda_correctness'):
 if r['outside_fp32']:assert int(r['outside_fp32'])==0
 if r['path']=='prefix':assert float(r['max_abs'])==0
assert len(read('teacher_summary'))==5
for r in read('teacher_summary'):
 assert int(r['n'])==846 and math.isfinite(float(r['kl']))
 def src(name):return ('evidence/p15/'+name if name.startswith('q') else 'raw/teacher_'+name)+'/rows.jsonl'
 trace.append(dict(run_id=r['run_id'],source=src(r['base'])+' + '+src(r['candidate']),fixture='evidence/p15/inputs.json',summary='teacher_tokens.csv'))
save('crosscheck',checks);save('runs',sorted(trace,key=lambda t:t['run_id']))
print(len(trace),'indexed comparisons and runs')
delta=[]
for x in map(json.loads,open('requests.jsonl')):
 if x['kind']!='hot':continue
 y=cold[x['round'],x['i']]
 j=next((j for j,(a,b) in enumerate(zip(x['ids'],y['ids'])) if a!=b),None)
 delta.append(dict(hot=x['key'],cold=y['key'],tag=x['tag'],hit_hot=x['hits'],hit_cold=y['hits'],first_zero_based=j,hot_token=x['ids'][j] if j!=None else '',cold_token=y['ids'][j] if j!=None else ''))
save('apc_pairs',delta)
