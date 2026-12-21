import csv,json,collections,re,sys
from pathlib import Path
R=Path('raw')
def load(n):return list(map(json.loads,open(n)))
def index(path):
 d=collections.defaultdict(lambda:collections.defaultdict(list))
 for x in load(path):d[x['key']][x.get('event',x.get('state'))].append(x)
 return d
def save(path,items):
 if not items:return
 with open(path,'w') as f:
  w=csv.DictWriter(f,items[0].keys());w.writeheader();w.writerows(items)
p=json.load(open('plan.json'))
steady='window_ms' in p
modes=p['modes']+([] if steady else ['chunk128'])
req=load('requests.jsonl')
members=[];pd=[];checks=[]
issues=[]
roles=['P','D']
for m in modes:
 q=[x for x in req if x['mode']==m]
 if not q:
  issues.append('missing '+m)
  continue
 roles=['P','D'] if m in ['pd','rep'] else ['P']
 for role in roles:
  logs=sorted(R.glob(f'{m}-{role}-*.log'))
  text=logs[-1].read_text(errors='replace')
  assignments=sorted(set(re.findall(r'rank (\d+) in world size (\d+) is assigned as DP rank (\d+), PP rank (\d+), TP rank (\d+), EP rank (\d+)',text)))
  assert len(assignments)==(2 if m in ['tp','ep','epnative'] else 1),(m,role,assignments)
  for rank,world,dp,pp,tp,ep in assignments:
   if m=='ep':assert 'P12 executed merged '+rank in text
   members.append(dict(mode=m,role=role,rank=rank,world=world,dp=dp,pp=pp,tp=tp,ep=ep,ep_enabled='--enable-expert-parallel' in text.splitlines()[0],source=logs[-1]))
  trace=load(R/f'{m}-{role}.queue')
  assert all(not x['async_on'] and x['apc']==(m=='apc') for x in trace if 'queue_ms' in x)
  step={z['key']:z for z in trace if 'queue_ms' in z}
  for kind in sorted(set(x['kind'] for x in q)):
   part=[x for x in q if x['kind']==kind and x['queue_'+role]!=None]
   stats=[step[x['engine_key']] for x in part]
   checks.append(dict(mode=m,role=role,kind=kind,n=len(part),prefix_hits=sum(x['hits'] for x in part),first_scheduled=sum(z['first_n'] for z in stats),max_waiting=max((z['waiting'] for z in stats),default=0),chunk=sorted(set(z['chunk'] for z in stats)),async_on=sorted(set(z['async_on'] for z in stats))))
 if m=='pd':P,D,G=map(index,[R/'P.jsonl',R/'D.jsonl',R/'gateway.jsonl'])
 keys=set()
 for x in q:
  assert x['key'] not in keys;keys.add(x['key'])
  assert x['plan']<=x['send']<=x['end'] and all(x['send']<=a<=x['end'] for a,b in x['events'])
  if x['kind']=='smoke':assert x['status']=='ok'
  if x['kind']=='open' and x['lag']>p['max_lag_ms']:issues.append('client late '+x['key'])
  if x['status']!='ok':
   issues.append(x['status']+' '+x['key']);continue
  fixture=p['jobs'][x['i']]
  assert x['input']==fixture['n'] and x['output']==fixture['out'] and x['echo'] and all(0<=v<50304 for v in x['ids'])
  if m=='pd':
   k=x['engine_key'];a,b,g=P[k],D[k],G[k]
   assert len(b['submit'])==len(b['DONE'])==1,k
   if len(a['notification'])!=1 or len(a['release'])!=1:issues.append('release not witnessed '+x['key'])
   assert b['receive'][0]['remote']==a['finish'][0]['blocks']
   z=b['DONE'][0]
   assert z['backend']=='UCX' and z['bytes']==((x['input']+15)//16)*2097152
   assert b['scheduled'][0]['n']==1 and z['t']<=b['scheduled'][0]['t']
   assert b['positions'][0]['remote']==x['input'] and b['positions'][0]['local']==0
   assert x['ids']==g['completed'][0]['tokens'] and x['ids'][0]==b['positions'][0]['first']
   pd.append(dict(run_id=x['run_id'],kind=x['kind'],request=x['key'],key=k,bytes=z['bytes'],elapsed_us=z['elapsed_us'],D_first=1,release=a['release'][0]['t'] if a['release'] else ''))
 for kind in (['open'] if steady else ['open','closed']+(['hot','cold'] if m=='apc' else [])):
  for j in range(p['rounds']):
   S=[x for x in q if x['round']==j and x['kind']==kind]
   assert sorted(x['i'] for x in S)==list(range(len(p['jobs'])))
   if kind=='cold' and sum(x['hits'] for x in S)>160:issues.append('unexpected cold hits '+str(j))
   if kind=='hot':assert sum(x['hits'] for x in S)>0
save('pd_transfers.csv',pd);save('ranks.csv',members);save('scheduling.csv',checks)
json.dump(issues,open('issues.json','w'),indent=1)
print(len(req),'requests',len(pd),'PD audited',len(issues),'flags')
