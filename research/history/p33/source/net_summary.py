from measure import D
import csv,statistics as st
with open('network.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['case','rows','median_us'])
 for name in ['default','copy','channels','one','local','host','simple']:
  if name=="copy" and (D/"transport_copy0.csv").stat().st_size==0:continue
  a={}
  for rank in [0,1]:
   for r in csv.DictReader(open(D/f'transport_{name}{rank}.csv')):
    a.setdefault((int(r['rows']),int(r['round'])),[]).append(float(r['us']))
  assert len(a)==72 and all(len(v)==2 for v in a.values())
  values=[]
  for n in sorted(set(k[0] for k in a)):
   us=st.median(max(a[n,i]) for i in range(12))
   w.writerow([name,n,us]);values.append(round(us,1))
  print(name,values)
