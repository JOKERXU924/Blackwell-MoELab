from pathlib import Path
import csv,datetime as dt,json,statistics as st
def samples(p):
 for line in csv.reader(open(p)):
  if len(line)!=8:continue
  t=dt.datetime.strptime(line[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
  yield t,int(line[1]),int(line[3]),int(line[4]),int(line[5]),int(line[6]),float(line[7])
def stats(key,i,a):
 z=[x for x in a if x[1]==i]
 if not z:return
 rows.append(dict(run_id=key,gpu=i,samples=len(z),first=z[0][0],last=z[-1][0],max_MiB=max(x[2] for x in z),mean_util=round(st.mean(x[3] for x in z),2),temp0=z[0][4],temp1=z[-1][4],temp_max=max(x[4] for x in z),median_clock_MHz=st.median(x[5] for x in z),max_W=max(x[6] for x in z)))
rows=[]
s=list(samples('raw/cuda.gpu'))
key=Path('id').read_text().strip()
lines=Path('raw/cuda.log').read_text().splitlines()[1:]
times=[(i,dt.datetime.fromisoformat(l[:19]+'.'+l[20:26]+l[-6:]).timestamp()) for i,l in enumerate(lines) if 'T' in l and '+' in l]
assert len(times)==22
for (i,x),(_,y) in zip(times,times[1:]):
 tag=lines[i+1].replace(' ','') if i<times[-2][0] else 'tf'
 for g in (0,1):stats(key+'-'+tag,g,[r for r in s if x<=r[0]<y])
for d in [Path('.'),Path('steady')]:
 t=int((d/'raw/epoch_diff').read_text())
 run=(d/'id').read_text().strip()
 for path in (d/'raw').glob('*.gpu'):
  mode=path.stem
  if mode in ('cuda','transition'):continue
  a=list(samples(path))
  for i in [0,1]:stats(run+'-'+mode+'-lifecycle',i,a)
  x=list(map(json.loads,open(d/'raw'/(mode+'.jsonl'))))
  for r in sorted(set(z['run_id'] for z in x)):
   part=[z for z in x if z['run_id']==r]
   start=(part[0]['start']+t)/1e9;end=(max(z['end'] for z in part)+t)/1e9
   for i in [0,1]:stats(r,i,[z for z in a if start<=z[0]<=end])
with open('resources.csv','w') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
