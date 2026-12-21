import csv,json,time,statistics as st,math,datetime as dt,collections
from pathlib import Path
R=Path('raw')
cfg=json.load(open('plan.json'))
slo=cfg['slo_ms']
diff=int((R/'epoch_diff').read_text())
def load(p):return list(map(json.loads,open(p))) if p.exists() else []
def save(name,a):
 if not a:return
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,a[0]);w.writeheader();w.writerows(a)
def pct(a,p):
 if not a:return ''
 a=sorted(a);j=(len(a)-1)*p;k=int(j)
 return round(a[k]+(a[min(k+1,len(a)-1)]-a[k])*(j-k),4)
def group(rows,key):
 ret=collections.defaultdict(list)
 for x in rows:ret[x[key]].append(x)
 return ret
def metric(rows):
 m={}
 for key in ['ttft','tpot','itl','e2e','queue','gw_wait','lag']:
  a=[u for row in rows for u in (row[key] if key=='itl' else [row[key]]) if u!=None]
  for p in [50,95,99]:m[f'{key}{p}']=pct(a,p/100)
 return m
def summary(rows):
 ok=[x for x in rows if x['status']=='ok']
 dur=sum((max(x['end'] for x in q)-min(x['start'] for x in q))/1e9 for q in group(rows,'round').values())
 out=sum(x['output'] for x in ok);ins=sum(x['input'] for x in ok)
 good=sum(x['good'] for x in ok)
 return dict(n=len(rows),ok=len(ok),failure=sum(x['status'] in ['error','timeout'] for x in rows),rejected=sum(x['status']=='reject' for x in rows),cancelled=sum(x['status']=='cancel' for x in rows),seconds=round(dur,6),input=ins,output=out,out_s=round(out/dur,3),total_s=round((out+ins)/dur,3),qps=round(len(ok)/dur,3),good=good,goodput=round(good/dur,3),peak_concurrent=max(x['concurrent'] for x in rows),lag_max=round(max(x['lag'] for x in rows),3),late=sum(x['lag']>cfg['max_lag_ms'] for x in rows),hits=sum(x['hits'] for x in rows),**metric(rows))
def gpu(m):
 a=[]
 for z in csv.reader(open(R/(m+'.gpu'))):
  if len(z)!=8:continue
  ts=dt.datetime.strptime(z[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
  a.append((int(ts.timestamp()*1e9)-diff,int(z[1]),int(z[3])))
 return a
def peak(a,rows):
 ret={}
 for i in [0,1]:
  z=[v for t,g,v in a if g==i and min(x['start'] for x in rows)<=t<=max(x['end'] for x in rows)]
  ret['gpu'+str(i)+'_MiB']=max(z,default='')
 return ret
gw=group(load(R/'gateway.jsonl'),'id')
allrows=[];reports=[];rounds=[];loads=[];pairs=[];ref={}
for m in cfg["modes"]+([] if "window_ms" in cfg else ["chunk128"]):
 data=load(R/(m+'.jsonl'))
 if len(data)<(160 if 'window_ms' in cfg else 70):continue
 queues={p:group(load(R/(m+'-'+p+'.queue')),'key') for p in 'PD'}
 mem=gpu(m)
 for x in data:
  key='cmpl-'+x['key']+'-0'
  x['gw_wait']=None
  if m=='pd' and gw[x['key']]:
   times={z['state']:z['t'] for z in gw[x['key']]}
   key=gw[x['key']][0]['key']
   if 'prefilling' in times:x['gw_wait']=(times['prefilling']-times['queued'])/1e6
  x['engine_key']=key
  x['queue']=None;x['hits']=0
  for p in 'PD':
   events=queues[p][key]
   x['queue_'+p]=next((z['queue_ms'] for z in events if 'queue_ms' in z),None)
   x['hits']+=sum(z.get('hit',0) for z in events)
   if x['queue_'+p]!=None:x['queue']=(x['queue'] or 0)+x['queue_'+p]
  x['ttft']=x['tpot']=x['e2e']=None;x['itl']=[];x['good']=False
  if x['status']=='ok':
   assert x['queue']!=None and (m!='pd' or x['queue_D']!=None and x['queue_P']!=None),key
   assert all(n>=1 for t,n in x['events'])
   assert sum(n for t,n in x['events'])==x['output']==cfg['jobs'][x['i']]['out']
   ts=[t for t,n in x['events'] for _ in range(n)]
   x['ttft']=(ts[0]-x['send'])/1e6;x['tpot']=(ts[-1]-ts[0])/1e6/(len(ts)-1)
   x['e2e']=(x['end']-x['send'])/1e6
   x['itl']=[(b-a)/1e6 for a,b in zip(ts,ts[1:])]
   x['good']=all(x[k]<=limit for k,limit in slo.items())
   ix=x['kind'],x['round'],x['i']
   if m=='single':ref[ix]=x['ids']
   if ix in ref and x['kind']!='smoke':
    a=ref[ix];b=x['ids'];idx=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),None)
    pairs.append(dict(run_id=x['run_id'],key=x['key'],same=idx==None,first=idx,base=a[idx] if idx!=None else '',this=b[idx] if idx!=None else ''))
  allrows.append(x)
 for kind,L in group(data,'kind').items():
  if kind=='smoke':continue
  if len(L)!=len(cfg['jobs'])*cfg['rounds']:continue
  assert all(x['echo'] for x in L if x['status']=='ok')
  if kind=='open':assert all(x['plan']-x['start']==cfg['jobs'][x['i']]['at_ms']*1000000 for x in L)
  a=[]
  for j,J in group(L,'round').items():
   rate=(len(J)-1)*1e9/(max(x['send'] for x in J)-min(x['send'] for x in J))
   v=dict(run_id=J[0]['run_id'],mode=m,kind=kind,send_rps=round(rate,3),**summary(J),**peak(mem,J))
   rounds.append(v);a.append(v['out_s'])
  reports.append(dict(mode=m,kind=kind,**summary(L),cv=round(st.stdev(a)/st.mean(a),4) if sum(a) else '',**peak(mem,L)))
  for tag,S in group(L,'tag').items():
   loads.append(dict(mode=m,kind=kind,tag=tag,n=len(S),good=sum(x['good'] for x in S),**metric(S)))
for item in reports+rounds+loads:
 if item['kind']!='open':
  for k in ['good','goodput']:
   if k in item:item[k]=''
save('rounds',rounds);save('service',reports);save('workloads',loads);save('matches',pairs)
with open('requests.jsonl','w') as f:
 for x in allrows:print(json.dumps(x),file=f)
for x in reports:
 if x['kind']=='open':print(*(x[k] for k in ['mode','ok','out_s','ttft50','ttft95','tpot50','goodput','gpu0_MiB','gpu1_MiB','lag_max']))
