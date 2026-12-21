# Public snapshot: configure the independent CUDA experiment root explicitly.
import os as _env
from pathlib import Path as _LabPath
__lab_root = _LabPath(_env.environ['MOELAB_CUDA_ROOT'])
"""P18 offline audit. No engine imports, no measurements or writes outside p18."""
import csv,hashlib,json,math,statistics as st,datetime as dt
from pathlib import Path
from collections import defaultdict,Counter
import torch
import numpy as np
torch.set_num_threads(3)
O=Path(__file__).resolve().parent
B=O.parent/'p17'
W=B.parents[1]
def js(p):return json.loads(p.read_text(encoding='utf8'))
def jl(p):return list(map(json.loads,p.read_text(encoding='utf8').splitlines()))
def csvrows(p):return list(csv.DictReader(p.open(encoding='utf8')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,d[0]);w.writeheader();w.writerows(d)
def med(a):return st.median(a)
manifest=(B/'SHA256SUMS').read_text().splitlines()
for row in manifest:assert sha(B/row[66:])==row[:64],row
print('manifest',len(manifest))
S=[];T=[];A=[];L=[];Q=[]
for stream in ('','steady'):
 d=B/stream;R=d/'raw';plan=js(d/'plan.json');base={};req={}
 modes=plan['modes']+([] if stream else ['chunk128'])
 gpu0=int((R/'epoch_diff').read_text())
 for m in modes:
  rr=jl(R/(m+'.jsonl'));assert len(rr)==len(set(r['key'] for r in rr))
  req[m]=rr
  for r in rr:
   j=plan['jobs'][r['i']]
   if r['kind']=='open':assert r['plan']==r['start']+j['at_ms']*10**6
   if m=='rep':assert int(r['port'])==1+r['i']%2
   if r['status']!='ok':
    assert r['http']==429 and r['status']=='reject';continue
   assert r['echo'] and r['input']==j['n']==len(j['ids']) and r['output']==len(r['ids'])==j['out']==sum(n for _,n in r['events'])
   assert r['reason']=='length' and r['http']==200
   tt=(r['events'][0][0]-r['send'])/1e6;tp=(r['events'][-1][0]-r['events'][0][0])/1e6/(j['out']-1)
   ee=(r['end']-r['send'])/1e6
   r.update(tt=tt,tp=tp,ee=ee,good=(tt<=350 and tp<=35 and ee<=1300))
   if m=='single':base[r['kind'],r['round'],r['i']]=r['ids']
  for k in dict.fromkeys(r['kind'] for r in rr):
   rows=[r for r in rr if r['kind']==k]
   rounds=[[r for r in rows if r['round']==j] for j in sorted(set(r['round'] for r in rows))]
   if k!='smoke':
    assert len(rounds)==3
    for u in rounds:assert sorted(r['i'] for r in u)==list(range(len(plan['jobs'])))
   span=sum(max(r['end'] for r in u)-u[0]['start'] for u in rounds)/1e9
   ok=[r for r in rows if r['status']=='ok']
   diff=sum(r['ids']!=base[k,r['round'],r['i']] for r in ok) if k in ('open','closed') else ''
   s=dict(run=rows[0]['run_id'][:-1]+'*',source=str((R/(m+'.jsonl')).relative_to(B)),n=len(rows),ok=len(ok),rejected=len(rows)-len(ok),good=sum(r['good'] for r in ok) if k=='open' else '',seconds=span,output=sum(r['output'] for r in ok),out_s=sum(r['output'] for r in ok)/span,lag=max((r['send']-r['plan'])/1e6 for r in rows),different=diff)
   s['ttft95']=np.percentile([r['tt'] for r in ok],95)
   s['ttft50']=med([r['tt'] for r in ok])
   if k in ('cold','hot'):
    hits={r['key']:r['hit'] for r in jl(R/'apc-P.queue') if 'hit' in r}
    s['hits']=sum(hits['cmpl-'+r['key']+'-0'] for r in ok)
   else:s['hits']=''
   S.append(s)
   if k=='open' and stream:
    member=lambda r,t:1e9<=t-r['start']<4.5e9
    c=[r for r in rows if member(r,r['plan'])];z=[r for r in c if r['status']=='ok']
    val=lambda name,p:np.percentile([r[name] for r in z],p)
    active=lambda off:sum(r['send']<r['start']+off*1e9<=r['end'] for r in rows)
    micro=[sum(r['good'] for r in z if r['round']==i)/3.5 for i in range(3)]
    g=[0,0]
    for f in csv.reader((R/(m+'.gpu')).open()):
     if len(f)!=8:continue
     t=dt.datetime.strptime(f[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()*1e9-gpu0
     if min(r['start'] for r in rows)<=t<=max(r['end'] for r in rows):g[int(f[1])]=max(g[int(f[1])],int(f[3]))
    T.append(dict(run=s['run'],n=len(c),success=len(z),good=sum(r['good'] for r in z),goodput=st.mean(micro),by_round=micro,out_s=sum(n for r in ok for t,n in r['events'] if member(r,t))/10.5,ttft50=val('tt',50),ttft95=val('tt',95),tpot50=val('tp',50),e2e95=val('ee',95),gpu0=g[0],gpu1=g[1],start=active(1),end=active(4.5)))
 def idx(f):
  a=defaultdict(lambda:defaultdict(list))
  for r in jl(R/(f+'.jsonl')):a[r['key']][r.get('event',r.get('state'))].append(r)
  return a
 if not stream:
  apc={(r['kind'],r['round'],r['i']):r['ids'] for r in req['apc']}
  print('APC diff',sum(y!=apc['hot',j,i] for (k,j,i),y in apc.items() if k=='cold'))
 p,h,b=map(idx,['P','D','gateway'])
 for device,obj in enumerate((p,h)):
  reg=obj['']['register'][0]
  assert int(reg['device'])==device and sum(reg['block_lengths'])==2097152
 for r in req['pd']:
  if r['status']!='ok':continue
  key=next(k for k in b if any(z['id']==r['key'] for z in b[k]['queued']))
  x,y=p[key],h[key]
  assert len(x['finish'])==len(y['submit'])==len(y['DONE'])==1
  done=y['DONE'][0]; sched=y['scheduled']; remote=y['positions'][0]
  assert x['finish'][0]['blocks']==y['receive'][0]['remote']
  assert done['backend']=='UCX' and done['bytes']==math.ceil(r['input']/16)*2097152
  assert done['t']<=sched[0]['t'] and sched[0]['n']==1 and remote['remote']==r['input'] and remote['local']==0
  assert sum(q['n'] for q in sched)==r['output']-1
  assert done['descriptors']*65536==done['bytes']
  assert r['ids']==b[key]['completed'][0]['tokens'] and r['ids'][0]==remote['first']
  A.append(dict(run=r['run_id'],client=r['key'],engine=key,prompt=r['input'],output=r['output'],bytes=done['bytes'],D_computed=sum(q['n'] for q in sched),expected=r['output']-1,notification=len(x['notification']),release=len(x['release'])))
print('requests',sum(r['n'] for r in S),sum(r['n'] for r in S if 'smoke' not in r['run']))
print('PD',Counter((r['D_computed']==r['expected'],r['release']) for r in A))
save('service_audit',S);save('steady_audit',T);save('pd_audit',A)
R=B/'raw'
for m in ('sequence','teach','prefix','halfblas','wmma','tf'):
 rows=csvrows(R/'tf.csv') if m=='tf' else sum((csvrows(R/f'{m}{i}.csv') for i in range(1,4)),[])
 for n in (32,128,512):
  if n==512 and m=='teach':continue
  raw=lambda name:np.fromfile(R/f'{name}{n}.bin','<f4').reshape(9,151936)
  y=raw(m);x=raw('sequence')
  assert np.isfinite(y).all()
  for stage in ['ttft','decode']:
   a=[r for r in rows if int(r['round'])>0 and int(r['length'])==n and (int(r['step'])==0 if stage=='ttft' else int(r['step'])>=2)]
   assert len(a)==(9 if stage=='ttft' else 63)
   assert all(int(r['token'])==int(y[int(r['step'])].argmax()) for r in a)
   L.append(dict(path=m,prompt=n,stage=stage,n=len(a),median_ms=med([float(r['ms']) for r in a]),max_abs_vs_sequence=np.max(np.abs(x-y)),bit_equal=x.tobytes()==y.tobytes()))
save('cuda_audit',L)
D=B/'evidence/p15';ids=js(D/'inputs.json')
def read(m,i):
 d=D/m if m.startswith('q') else R/('teacher_'+m)
 f=d/f'{i}.pt';info=jl(d/'rows.jsonl')[i]
 assert sha(f)==info['sha256'] and info['ids']==ids[i] and ids[i][-1]==50279
 a=torch.load(f,map_location='cpu',weights_only=True)
 assert a.shape==(len(ids[i])-1,50304) and torch.isfinite(a).all()
 return a
for m,n in [('single','tp'),('single','epnative'),('epnative','ep'),('single','q0'),('q0','q64')]:
 cnt=miss=fail=0;sa=sb=sk=0.;mx=0.
 for i,tok in enumerate(ids):
  x=read(m,i);y=read(n,i)
  for j in range(0,len(tok)-1,7):
   a,b=[z[j:j+7].double() for z in (x,y)]
   t=torch.tensor(tok[j+1:j+8])
   u,v=[z-z.logsumexp(1,keepdim=True) for z in (a,b)]
   sa-=float(u.gather(1,t[:,None]).sum());sb-=float(v.gather(1,t[:,None]).sum())
   sk+=float((u.exp()*(u-v)).sum());cnt+=len(t);miss+=int((u.argmax(1)!=v.argmax(1)).sum())
   err=(a-b).abs().amax(1);mx=max(mx,float(err.max()))
   fail+=int(((err>.5)|((a-b).norm(dim=1)>.02*a.norm(dim=1))|(torch.cosine_similarity(a,b)<.9998)).sum())
 Q.append(dict(base=m,candidate=n,tokens=cnt,ppl_base=math.exp(sa/cnt),ppl_candidate=math.exp(sb/cnt),ratio=math.exp((sb-sa)/cnt),kl=sk/cnt,top_diff=miss,absmax=mx,outside_bf16=fail if n!='q64' else 'N/A'))
save('quality_audit',Q)
print('quality',[(r['candidate'],r['outside_bf16']) for r in Q])
H=[]
def log(key,unit,v):
 H.append(dict(source=key,unit=unit,n=len(v),median=med(v),maximum=max(v)))
E=B/'evidence'
for m in ['native','all']:
 f=f'p11/{m}_time.json'
 log(f,'ms',[a['ms'] for a in js(E/f) if a['round']>=0 and a['prompt']==17])
for m in ['native','native_qk','owner','reuse','merged']:
 log('p12/critical_steps.csv '+m,'ms',[max(float(a['r0']),float(a['r1'])) for a in csvrows(E/'p12/critical_steps.csv') if a['mode']==m and a['n']=='17' and int(a['step'])>0])
for a in csvrows(E/'p15/memory.csv'):
 g=a['group'];f=E/f'p15/m{g}.json'
 if not f.exists():f=B.parent/f'p15/raw/m{g}.json'
 x=js(f)
 assert sum(int(a[k]) for k in 'expert scale unquantized other_buffers kv other_allocated'.split())==x['loaded']['allocated']==int(a['resident'])
 f=B.parent/f'p15/raw/process{g}.csv'
 if f.exists():
  v=[int(row[2]) for row in list(csv.reader(f.open()))[1:] if int(row[1])==x['pid']]
  assert max(v)==int(a['process_peak_MiB'])
  log(f.name+' PID '+a['pid'],'MiB',v)
f=W/'p08/run/logs/rss.csv'
if not f.exists():f=__lab_root / 'p08/run/logs/rss.csv'
if f.exists():
 rows=csvrows(f)
 assert len(set(x['sha256'] for x in rows))==1
 for key in ['old','s64','matched64']:
  log('p08/rss.csv '+key,'MiB',[int(x['hwm_kib'])/1024 for x in rows if x['name'].startswith(key)])
save('history_audit',H)
