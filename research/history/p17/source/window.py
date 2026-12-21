# Run from steady/, after ../service_report.py
import sys
sys.path.insert(0,'..')
from service_report import *
W=[]
s,e=cfg['window_ms']
for mode in cfg['modes']:
 L=[x for x in allrows if x['kind']=='open' and x['mode']==mode]
 if not L:continue
 for i in [0,1,2,'pool']:
  rows=L if i=='pool' else [x for x in L if x['round']==i]
  dur=(e-s)/1000*(3 if i=='pool' else 1)
  cohort=[x for x in rows if s*1e6<=x['plan']-x['start']<e*1e6]
  a=[x for x in cohort if x['status']=='ok']
  complete=[x for x in rows if x['status']=='ok' and s*1e6<=x['end']-x['start']<e*1e6]
  delivered=sum(n for x in rows if x['status']=='ok' for t,n in x['events'] if s*1e6<=t-x['start']<e*1e6)
  closed=sum(x['input']+x['output'] for x in complete)
  prev=lambda t:sum(x['send']<x['start']+t*1e6<=x['end'] for x in rows)
  assert len(cohort)==round(dur*cfg['open_rps'])
  val=dict(mode=mode,round=i,dur=dur,arrivals=len(cohort),successful=len(a),good=sum(x['good'] for x in a),goodput=round(sum(x['good'] for x in a)/dur,3),reject=sum(x['status']=='reject' for x in cohort),other_error=sum(x['status'] not in ['ok','reject'] for x in cohort),inflight_start=prev(s),inflight_end=prev(e),completed=len(complete),completion_qps=round(len(complete)/dur,3),out=delivered,out_s=round(delivered/dur,3),completed_total_s=round(closed/dur,3),**metric(cohort))
  W.append(val)
save('window',W)
