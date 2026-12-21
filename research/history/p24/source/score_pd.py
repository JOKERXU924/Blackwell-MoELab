import json,statistics as st,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from drain import audit,records
a=audit()
assert a['P_free']==a['D_free']==255 and not any(a[k] for k in ('P_missing','D_missing','incomplete','grants','pending'))
rr=records('pd.jsonl')
assert len(rr)==len(set(x['key'] for x in rr))==160
assert not list(Path('live').glob('*.pin'))
plan=json.load(open('plan.json'))
g={x['id']:x['key'] for x in records('gateway.jsonl') if x['state']=='queued'}
d=collections.defaultdict(lambda:collections.defaultdict(list))
for x in records('D.jsonl'):d[x['key']][x['event']].append(x)
def metrics(x):
 t=x['events']
 return [(t[0][0]-x['send'])/1e6,(t[-1][0]-t[0][0])/1e6/(x['output']-1),(x['end']-x['send'])/1e6]
for x in rr:
 if x['status']!='ok':
  assert x['http']==429
  continue
 j=plan['jobs'][x['i']]
 assert x['input']==j['n'] and x['output']==len(x['ids'])==j['out'] and x['echo']
 v=d[g[x['key']]]
 z,=v['DONE']
 assert z['backend']=='UCX' and z['bytes']==((x['input']+15)//16)*2097152
 assert v['positions'][0]['remote']==x['input'] and v['positions'][0]['first']==x['ids'][0]
 assert z['t']<=v['scheduled'][0]['t'] and v['scheduled'][0]['n']==1 and sum(y['n'] for y in v['scheduled'])==x['output']-1
 x['good']=all(i<=l for i,l in zip(metrics(x),(350,35,1300)))
def member(t,x):return 1e9<=t-x['start']<4.5e9
r=[x for x in rr if x['kind']=='open']
window=[x for x in r if member(x['plan'],x)]
ok=[x for x in window if x['status']=='ok']
assert len(r)==150 and len(window)==105
out=dict(run=Path('id').read_text().strip(),all_reject=sum(x['status']!='ok' for x in r),all_good=sum(x.get('good',False) for x in r),success=len(ok),good=sum(x['good'] for x in ok),goodput=sum(x['good'] for x in ok)/10.5,ttft50=st.median(metrics(x)[0] for x in ok),read50_ms=st.median(d[g[x['key']]]['DONE'][0]['elapsed_us'] for x in ok)/1000,lagmax=max(x['lag'] for x in r),out_s=sum(n for x in r if x['status']=='ok' for t,n in x['events'] if member(t,x))/10.5)
print(out)
Path('score.json').write_text(json.dumps(out,indent=2))
