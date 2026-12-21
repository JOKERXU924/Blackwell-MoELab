import glob,json,collections
ref={}
for arm in ['base','direct']:
 d={'base':'../p26-base-2aKYIKA7/raw','direct':'../p26-direct-CFTEZ3fl/raw'}[arm]
 a=[r for r in map(json.loads,open(d+'/ep.jsonl')) if r['kind']=='open']
 q={r['key'][5:-2]:r for r in map(json.loads,open(glob.glob(d+'/*.queue')[0])) if 'first_n' in r}
 jobs=json.load(open('../p17/steady/plan.json'))['jobs']
 req={};fork={};steps=[]
 for j in range(3):
  ev=[]
  for x in a:
   if x['round']!=j:continue
   k=str(50*j+x['i'])
   req[k]=dict(prompt=jobs[x['i']]['ids'],ids=x['ids'],first=q[x['key']]['first_n'])
   if arm=='base':ref[k]=x['ids']
   elif ref[k]!=x['ids']:fork[k]=next(i for i,(u,v) in enumerate(zip(ref[k],x['ids'])) if u!=v)
   ev.extend((t,k,i) for i,(t,n) in enumerate(x['events']) if n==1)
  s=[[]]
  for t,k,i in sorted(ev):
   if s[-1] and t-s[-1][-1][0]>8000000:s.append([])
   s[-1].append((t,k,i))
  add=[[] for _ in s]
  for h,l in enumerate(s):
   for t,k,i in l:
    if i==0:add[h-int(req[k]['first']<len(req[k]['prompt']))].append(k)
  for l,b in zip(s,add):steps.append([sorted(b,key=int),{k:i for t,k,i in l}])
  for k in set(k for t,k,i in ev):
   seq=[h for h,(_,e) in enumerate(steps) if k in e]
   assert len(seq)==len(req[k]['ids'])==seq[-1]-seq[0]+1,k
 print(arm,len(steps),len(fork))
 json.dump([req,steps],open(arm+'.json','w'))
assert len(fork)==29
json.dump(fork,open('fork.json','w'))
solo=[]
for k,i in fork.items():
 req[k]['ids']=ref[k][:i+1]
 for j in range(i+1):solo.append(([k] if not j else [],{k:j}))
json.dump([req,solo],open('solo.json','w'))
