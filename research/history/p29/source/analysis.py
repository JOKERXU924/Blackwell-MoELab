import csv,collections,hashlib,statistics as st,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
V=D.parent
def read(p):return [json.loads(x) for x in p.read_text().splitlines()]
def dump(p,a):
 with (D/p).open('w') as f:
  w=csv.DictWriter(f,a[0]);w.writeheader();w.writerows(a)
def key(x):return (x['round'],x['i'])
ref={key(r):r['ids'] for r in read(V/'p17/steady/raw/single.jsonl') if r['kind']=='open'}
out=[];step=[]
for name in sys.argv[1:]:
 p=V/name
 for f in ('plan.json','client.py'):assert (p/f).read_bytes()==(V/'p17/steady'/f).read_bytes()
 staged=name.startswith(("p25-","p29-","p29g-"))
 s=json.loads((p/'score.json').read_text())
 raw=p/'raw'
 flow={x['id']:x['key'] for x in read(raw/'gateway.jsonl') if x['state']=='queued'}
 E=collections.defaultdict(dict)
 for label in 'PD':
  events=read(raw/(label+'.jsonl'))
  for x in events:
   if x['event'] in ['d2h','h2d','receive','submit','DONE','notification','release'] or (label=='P' and x['event']=='finish'):
    assert x['event'] not in E[x['key']]
    E[x['key']][x['event']]=x
 a=read(raw/'pd.jsonl')
 assert len(a)==160
 times=[]
 for r in a:
  if r['status']!='ok':continue
  u=E[flow[r['key']]]
  assert u['finish']['blocks']==u['receive']['remote']
  assert 'release' in u and 'notification' in u
  z=u['DONE']
  assert z['bytes']==len(u['receive']['remote'])*2097152 and z['backend']=='UCX'
  if staged:
   assert u['d2h']['blocks']==sorted(u['receive']['remote'])
   assert u['h2d']['blocks']==sorted(u['receive']['local'])
   assert u['d2h']['t']<=u['submit']['t']<=z['t']<=u['h2d']['t']
  if r['kind']!='open':continue
  win=1e9<=r['plan']-r['start']<4.5e9
  row=dict(run=s['run'],key=r['key'],n=r['input'],window=win,bytes=z['bytes'],read=z['elapsed_us']/1000,d2h=u.get('d2h',{}).get('elapsed_us',0)/1000,h2d=u.get('h2d',{}).get('elapsed_us',0)/1000,match=int(ref[key(r)]==r['ids']))
  row['sum_ms']=row['d2h']+row['read']+row['h2d']
  times.append(row);step.append(row)
 for k in ['read','d2h','h2d','sum_ms']:s[k+'_p50']=st.median(t[k] for t in times if t['window'])
 s['different']=sum(not t['match'] for t in times)
 s['bytes_total']=sum(t['bytes'] for t in times)
 print(s)
 out.append(s)
dump('verified.csv',out);dump('transfers.csv',step)
