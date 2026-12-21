import statistics as st,csv,math,collections
g=collections.defaultdict(list)
for r in csv.DictReader(open('events.csv')):
 g[int(r['n']),int(r['batch']),r['arm']].append(float(r['us']))
assert len(g)==56 and all(len(v)==15 for v in g.values())
ratios=[]
with open('operator.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['N','batch','serial_median_us','bmm_median_us','serial_p95_us','bmm_p95_us','serial_over_bmm'])
 for n in (64,2048,6144,25152):
  for b in range(2,9):
   x,y=g[n,b,'serial'],g[n,b,'bmm']
   a,c=st.median(x),st.median(y)
   ratios.append(a/c)
   w.writerow([n,b,a,c,*[st.quantiles(v,n=100,method='inclusive')[94] for v in [x,y]],a/c])
   if b==8 or a<c: print(n,b,round(a,2),round(c,2),round(a/c,3))
print('wins',sum(r>1 for r in ratios),'geomean',st.geometric_mean(ratios))
import ast,json
counts=json.load(open('counts.json'))[-1][0]
cost=[sum(st.median(g[ast.literal_eval(k)+(m,)])*v for k,v in counts.items()) for m in ['serial','bmm']]
print('call-weighted model, ratio of sums',cost[0]/cost[1])
