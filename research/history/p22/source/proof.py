import csv,json,collections
from drain import records,audit
def events(role):
 a=collections.defaultdict(lambda:collections.defaultdict(list))
 for r in records(role+'.jsonl'):a[r['key']][r.get('event',r.get('state'))].append(r)
 return a
p,d,g=map(events,['P','D','gateway'])
ids={v['queued'][0]['id']:k for k,v in g.items()}
assert len(ids)==len(g)
jobs=json.load(open('plan.json'))['jobs']
rows=records('pd.jsonl')
assert len(rows)==len(set(r['key'] for r in rows))==70
with open('proof.csv','w') as f:
 w=csv.writer(f);w.writerow(['client','engine','bytes','D_tokens','output','P_released','P_free_event','D_free_event'])
 freed=[{x['key'] for x in records('pd-'+r+'.queue') if 'free_blocks' in x} for r in 'PD']
 for r in rows:
  assert r['status']=='ok' and r['echo'] and r['input']==jobs[r['i']]['n']
  k=ids[r['key']]
  u,v=p[k],d[k]
  assert len(u['notification'])==len(u['release'])==len(v['DONE'])==len(v['submit'])==1
  assert u['finish'][0]['blocks']==v['receive'][0]['remote']
  z=v['DONE'][0];s=v['scheduled']
  assert z['t']<=s[0]['t'] and s[0]['n']==1 and z['backend']=='UCX'
  assert v['positions'][0]['remote']==r['input'] and z['bytes']==((r['input']+15)//16)*2097152
  assert sum(x['n'] for x in s)==r['output']-1
  assert g[k]['completed'][0]['tokens']==r['ids'] and r['ids'][0]==v['positions'][0]['first']
  assert k in freed[0] and k in freed[1]
  w.writerow([r['key'],k,z['bytes'],sum(x['n'] for x in s),r['output'],1,1,1])
print('PASS',audit())
