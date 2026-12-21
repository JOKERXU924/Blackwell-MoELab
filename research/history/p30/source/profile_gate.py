"""Record backend evidence for this exact dispatch, without counting profiler timings."""
import csv,ast,collections
rows=collections.defaultdict(list)
for v in csv.DictReader(open('kernels.csv')):
 if 'gemvx::kernel' in v['kernel']:
  rows[int(v['n']),int(v['batch']),v['arm']].append(v)
with open('dispatch.csv','w') as f:
 w=csv.writer(f);w.writerow(['n','batch','physical_n','physical_batch','serial_calls','batched_calls','block','same_kernel'])
 for n in (64,2048,6144,25152):
  for b in range(2,9):
   old=rows[n,b,'serial']
   new=rows[n,b,'bmm']
   padded=n in (2048,6144)
   m=max(b,5) if padded else b
   assert len(old)==b and len(new)==1,(n,b,len(old),len(new))
   match=all(v['kernel']==new[0]['kernel'] and v['block']==new[0]['block'] for v in old)
   grid=ast.literal_eval(new[0]['grid'])
   assert match and grid[2]==m and grid[0]*4==n+4*padded,(n,b,match,grid)
   w.writerow([n,b,n+4*padded,m,len(old),len(new),new[0]['block'],match])
print('28/28 shapes used matching gemvx kernels and block dimensions')
