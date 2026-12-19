from pathlib import Path
from collections import defaultdict
import csv,json,math,statistics as st,sys
D=Path(sys.argv[1])
base='blas' if D.name=='fp' else 'halfblas'
read=lambda f:list(csv.DictReader(open(f)))
S={x['id']:x for x in read('shapes.csv')}
F=json.loads((D/'frozen.json').read_text())
T=defaultdict(list)
def pct(a,p):
 a=sorted(a);t=(len(a)-1)*p;i=int(t)
 return a[i]+(t-i)*(a[math.ceil(t)]-a[i])
valid=defaultdict(list)
for x in read(D/'check/check.csv'):
 assert int(x['bad'])==0
 if x['set']!='padded':valid[x['id'],x['backend']].append(float(x['max_abs']))
for r in range(1,4):
 seen=set()
 for x in read(D/f'r{r}/raw.csv'):
  i=x['id'];b=x['backend'];s=int(x['sample'])
  assert int(x['round'])==r and int(x['inner'])==20 and 0<=s<30 and (i,b,s) not in seen
  seen.add((i,b,s))
  for clock,scale in [('event_ms',1000),('wall_ns',.001)]:
   u=float(x[clock])*scale/20
   assert math.isfinite(u) and u>0
   for z in [r,0]:T[i,b,clock,z].append(u)
 assert seen=={(i,b,s) for i,b in valid for s in range(30)}
 assert all(int(x['bad'])==0 for x in read(D/f'r{r}/check.csv'))
def med(i,b,r=0,c='event_ms'):return st.median(T[i,b,c,r])
def ratio(i,b,r=0,c='event_ms'):return med(i,base,r,c)/med(i,b,r,c)
def writer(name,cols):
 f=open(D/name,'w')
 w=csv.writer(f);w.writerow(cols.split());return w
w=writer('stats.csv','id backend clock round n p05_us median_us p95_us p99_us ratio max_abs')
for (i,b,c,r),a in T.items():
 assert len(valid[i,b])==3
 w.writerow([i,b,c,r or 'all',len(a),*[pct(a,p) for p in [.05,.5,.95,.99]],ratio(i,b,r,c),max(valid[i,b])])
out=writer('dispatch.csv','id set frequency source candidate tune_ratio r1 r2 r3 candidate_ratio backend reason blas_us chosen_us ratio')
policy={}
for i,x in S.items():
 b,src,g=F[i]
 rates=[ratio(i,b,r) for r in [1,2,3]]
 chosen=b if min(rates)>1 else base
 reason=('attention_library' if x['batch']!='1' else 'tune_margin' if b==base else 'round_veto' if chosen==base else 'confirmed')
 policy[i]=chosen
 out.writerow([i,x['set'],x['count'],src,b,g,*rates,ratio(i,b),chosen,reason,med(i,base),med(i,chosen),ratio(i,chosen)])
 print(i[:17],b,round(ratio(i,b),3),chosen) if b!=base or x['set']=='holdout' else None
with open(D/'policy.txt','w') as f:
 for i,b in policy.items():print(i,b,file=f)
summary=writer('aggregate.csv','group strategy n wins losses ties arithmetic geometric freq_mean freq_total')
for group in ['all','model','edge','holdout','projection']:
 keys=[i for i,x in S.items() if group=='all' or x['set']==group or (group=='projection' and x['batch']=='1')]
 for label in ['frozen','dispatch','M_le_32']+sorted({b for i,b in valid}):
  def pick(i):
   if label=='frozen':return F[i][0]
   if label=='dispatch':return policy[i]
   b=label
   if label=='M_le_32':
    b=('small4' if base=='blas' else 'wmma') if int(S[i]['M'])<=32 else base
   return b if (i,b) in valid else base
  V=[ratio(i,pick(i)) for i in keys];freq=[int(S[i]['count']) for i in keys]
  summary.writerow([group,label,len(V),sum(x>1 for x in V),sum(x<1 for x in V),V.count(1),st.mean(V),st.geometric_mean(V),sum(v*f for v,f in zip(V,freq))/sum(freq) if sum(freq) else '',sum(f*med(i,base) for i,f in zip(keys,freq))/sum(f*med(i,pick(i)) for i,f in zip(keys,freq)) if sum(freq) else ''])
pairs=writer('ablation.csv','id from to old_us new_us old_over_new')
for chain in [['naive','shared16','reg16x2','reg32x2','tile32x4','tile64x4','tile64x8x2'],['naive','warp','vec4','gemv'],['vec4','small4'],['halfblas','wmma']]:
 for a,b in zip(chain,chain[1:]):
  for i in S:
   if (i,a) in valid and (i,b) in valid:pairs.writerow([i,a,b,med(i,a),med(i,b),med(i,a)/med(i,b)])
