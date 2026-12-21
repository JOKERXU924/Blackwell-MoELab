import json,statistics as st,math
from pathlib import Path
D=Path(__file__).resolve().parent
cfg=json.load(open(D/'design.json'))
plan=json.load(open(D/'plan.json'))
jobs=plan['jobs']
ref=json.load(open(D/'reference.json'))
assert len(jobs)==50 and all(j['at_ms']==i*100 for i,j in enumerate(jobs))
assert all(ref[str(i)]==ref[str(i+50)]==ref[str(i+100)] for i in range(50))
def read(p):
 with open(p) as f:return list(map(json.loads,f))
def evaluate(d,tag,rate,phase,attempt,requests,queue):
 assert len(requests)==50*cfg['confirm_cycles' if phase=='confirm' else 'cycles']
 requests=sorted(requests,key=lambda r:r['i'])
 start=requests[0]['start']
 n=len(requests)
 trim=cfg['trim']
 begin=start+round(trim*1e9/rate)
 end=start+round((n-trim)*1e9/rate)
 span=(end-begin)/1e9
 def win(t):return begin<=t<end
 out=inp=complete=0
 changes=0
 for i,r in enumerate(requests):
  assert r['i']==i and r['run_id']==tag and r['start']==start
  assert r['plan']==start+round(i*1e9/rate) and r['send']>=r['plan']
  assert abs((r['send']-r['plan'])/1e6-r['lag'])<1e-6
  job=jobs[i%50]
  assert r['tag']==job['tag']
  r['good']=False
  r['window']=win(r['plan'])
  if r['status']!='ok':continue
  assert r['echo'] and r['input']==len(job['ids']) and r['output']==job['out']==len(r['ids'])==sum(x[1] for x in r['events'])
  expected=ref[str(i%50)]
  if expected!=r['ids']:
   changes+=1
   r['first_diff']=next(j for j,(a,b) in enumerate(zip(expected,r['ids'])) if a!=b)
  t0,t1=r['events'][0][0],r['events'][-1][0]
  q=queue[r['key']]
  assert r['send']<=q['t']<=t0<=t1<=r['end'] and not q['async_on'] and not q['apc'] and q['chunk']
  r.update(ttft=(t0-r['send'])/1e6,tpot=(t1-t0)/1e6/(r['output']-1),e2e=(r['end']-r['send'])/1e6,queue=q['queue_ms'],waiting=q['waiting'])
  r['good']=all(r[k]<=v for k,v in plan['slo_ms'].items())
  out+=sum(num for t,num in r['events'] if win(t))
  if win(r['end']):complete+=1;inp+=r['input']
 mid=[r for r in requests if r['window']]
 assert len(mid)==n-2*trim
 ok=[r for r in mid if r['status']=='ok']
 good=sum(r['good'] for r in mid)
 fails=sum(r['status']!='ok' for r in requests)
 seg=cfg['queue_segment']
 def med(a):return st.median(r['queue'] for r in a) if a else None
 drift=(med(ok[-seg:])-med(ok[:seg])) if len(ok)>=2*seg else None
 ontime=max(r['lag'] for r in requests)<=plan['max_lag_ms']
 stable=ontime and not fails and complete>=cfg['min_complete']*len(mid) and drift<=cfg['drift_ms']
 rec=dict(run=tag,arm=d.name.split('-')[1],phase=phase,rate=rate,attempt=attempt,n=n,window_n=len(mid),duration=span,late=sum(r['lag']>plan['max_lag_ms'] for r in requests),lag_max=max(r['lag'] for r in requests),valid=ontime,fail=fails,reject=sum(r['status']=='reject' for r in requests),diff=changes,complete=complete,complete_rps=complete/span,out_s=out/span,total_s=(out+inp)/span,good=good,goodput=good/span,full_good=sum(r['good'] for r in requests),concurrency=max(r['concurrent'] for r in requests),early_ms=med(ok[:seg]),late_ms=med(ok[-seg:]),drift_ms=drift,sustainable=stable)
 for key in ('queue','ttft','tpot','e2e','waiting'):
  a=[r[key] for r in ok]
  rec[key+'50']=st.median(a) if a else None
  rec[key+'95']=st.quantiles(a,n=100,method='inclusive')[94] if len(a)>1 else None
 rec['knee_hit']=bool(rec['queue95']!=None and rec['queue95']>cfg['knee_ms'])
 return rec
def queues(d):
 return {x['key'][5:-2]:x for x in read(d/'raw/ep-P.queue') if 'queue_ms' in x}
def boundary(rows):
 valid=sorted([x for x in rows if x['valid'] and x['phase']!='confirm'],key=lambda r:r['rate'])
 knee=next((x['rate'] for x,y in zip(valid,valid[1:]) if x['knee_hit'] and y['knee_hit']),None)
 return valid,knee
