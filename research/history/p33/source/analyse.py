"""Audit the raw measurements and aggregate only whole planned points."""
import sys,csv,collections,json,hashlib,statistics as st
from measure import D,cfg,plan,ref,read,queues,evaluate,boundary
V=D.parent
def write(name,rows):
 if not rows:return
 with (D/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def assess(d,partial=False):
 arm=d.name.split('-')[1]
 src=D if arm in ('graph','fusion','mixed','expert') else V/('p33net' if arm=='local' else 'p33tile' if arm=='tile' else 'p33fix')
 if d.name.startswith("pair33-"):src=V/"p33pair"
 for f in ['measure.py','design.json','reference.json','plan.json','client.py','parity.py','stable.py']:
  assert (d/f).read_bytes()==(src/f).read_bytes(),(d,f)
 arm=d.name.split('-')[1]
 raw=d/'raw'
 log=next(raw.glob('ep-P-*.log')).read_text(errors='replace')
 assert ('Graph capturing finished' in log)==(arm!='bmm')
 for rank in range(2):
  assert f'P26 ready {rank} stable' in log
  assert any(f'Worker_TP{rank}_EP{rank}' in l and 'P30 batched' in l for l in log.splitlines())
  lines=[l for l in log.splitlines() if f'Worker_TP{rank}_EP{rank}' in l]
  for mark,should in [('P31 fused',arm in ['fusion','expert','trim','fix','tile','local']),('P31 grouped',arm in ['mixed','expert','trim','fix','tile','local']),('P33 split',arm in ['fix','split','tile'])]:
   assert any(mark in l for l in lines)==should,(d,rank,mark)
 for f in (src/'moelab_ep').glob('*.py'):assert (d/'moelab_ep'/f.name).read_bytes()==f.read_bytes()
 for s in ["'tensor_parallel_size': 2","'enable_expert_parallel': True","'dtype': 'bfloat16'","'num_gpu_blocks_override': 256","'max_num_seqs': 8","'max_num_batched_tokens': 1024"]:assert s in log
 assert (d/'queue17.py').read_bytes()==(V/'p17/queue17.py').read_bytes()
 assert (d/'modes.sh').read_bytes()==(V/'p17/modes.sh').read_bytes()
 rr=collections.defaultdict(list)
 sm=[]
 for r in read(raw/'ep.jsonl'):
  if r['kind']=='smoke':sm.append(r)
  else:rr[r['run_id']].append(r)
 assert len(sm)==10 and all(r['status']=='ok' for r in sm)
 q=queues(d);res=[];by_request=[];different=[];work=[]
 for stored in read(raw/'points.jsonl'):
  tag=stored['run']
  items=rr.pop(tag)
  p=evaluate(d,tag,stored['rate'],stored['phase'],stored['attempt'],items,q)
  assert p==stored,(tag,'raw/point mismatch')
  long=[r for r in items if r['window'] and r['status']=='ok' and r['output']==64]
  assert len(long)==2*p['window_n']//5
  p.update(long_n=len(long),long50=st.median(r['e2e'] for r in long),long95=st.quantiles([r['e2e'] for r in long],n=100,method='inclusive')[94],long_e2e_pass=sum(r['e2e']<=plan['slo_ms']['e2e'] for r in long),long_good=sum(r['good'] for r in long))
  res.append(p)
  for r in items:
   by_request.append({k:r.get(k) for k in ('run_id','i','tag','status','input','output','start','plan','send','end','lag','concurrent','window','queue','waiting','ttft','tpot','e2e','good','first_diff')})
   if 'first_diff' in r:
    j=r['first_diff'];different.append(dict(key=r['key'],pos=j,expected=ref[str(r['i']%50)][j],actual=r['ids'][j]))
  for grp in sorted({r['tag'] for r in items}):
   batch=[r for r in items if r['window'] and r['tag']==grp]
   ok=[r for r in batch if r['status']=='ok']
   work.append(dict(run=tag,arm=arm,rate=p['rate'],phase=p['phase'],valid=p['valid'],tag=grp,n=len(batch),success=len(ok),good=sum(x['good'] for x in batch),**{k:st.median(x[k] for x in ok) if ok else None for k in ('ttft','tpot','e2e','queue')}))
 if not partial:assert not rr
 return res,by_request,different,work
def summary(arm,rows):
 clean=[r for r in rows if r['valid']]
 coarse,knee=boundary(rows)
 assert len({r['rate'] for r in coarse})==len(coarse)
 paired=[x for x in clean if x['phase']=='confirm' and x['sustainable'] and any(y['rate']==x['rate'] and y['sustainable'] for y in coarse)]
 if not paired:return None
 cap=max(paired,key=lambda x:x['rate'])
 above=next((x for x in clean if x['phase']=='confirm' and x['rate']==cap['rate']+1),None)
 peak=max(coarse,key=lambda x:(x['goodput'],-x['rate']))
 best=max((r for r in coarse if r['sustainable']),key=lambda r:r['out_s'])
 return dict(arm=arm,knee=knee,capacity=cap['rate'],confirm_run=cap['run'],next_rate=above['rate'] if above else None,next_pass=above['sustainable'] if above else None,**{k:cap[k] for k in ['complete_rps','out_s','total_s','queue50','queue95','drift_ms','ttft50','ttft95','tpot50','tpot95','e2e95','goodput','full_good','n']},peak_sweep_goodput=peak['goodput'],peak_goodput_rps=peak['rate'],peak_passing_sweep_out_s=best['out_s'],peak_passing_sweep_rps=best['rate'],valid_n=sum(x['n'] for x in clean),invalid_points=len(rows)-len(clean),fail=sum(x['fail'] for x in clean),diff=sum(x['diff'] for x in clean))
if __name__=='__main__':
 assert (D/'plan.json').read_bytes()==(V/'p17/steady/plan.json').read_bytes()
 names=sys.argv[1:] or [l for dr in [D,V/'p33fix',V/'p33tile',V/'p33net'] for l in (dr/'service.log').read_text().splitlines() if l.startswith('p33-')]
 records=[];allrequests=[];changes=[];workloads=[];out=[]
 for name in names:
  rows,requests,diffs,work=assess(V/name)
  records.extend(rows);allrequests.extend(requests);changes.extend(diffs);workloads.extend(work)
  s=summary(name.split('-')[1],rows)
  if s:out.append(s)
  print(name,len(rows),'points',len(requests),'requests',len(diffs),'diff',s and (s['knee'],s['capacity'],s['out_s'],s['goodput']))
 write('points',records);write('requests',allrequests);write('divergences',changes);write('capacity',out);write('workloads',workloads)
