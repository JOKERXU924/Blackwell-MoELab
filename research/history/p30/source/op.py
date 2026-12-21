"""Standalone synthetic SM120 projection check and CUDA-event windows."""
import torch,csv,json,stable,sys
torch.manual_seed(5090)
assert stable.enabled and not stable.verify
profile='profile' in sys.argv
with open('kernels.csv' if profile else 'events.csv','x') as f:
 out=csv.writer(f)
 out.writerow(['n','batch','arm','grid','block','kernel'] if profile else ['n','batch','arm','round','us'])
 for n in (64,2048,6144,25152):
  w=torch.randn(n,2048,device='cuda',dtype=torch.bfloat16)
  p=stable.prepare(w)
  for b in range(2,9):
   x=torch.randn(b,2048,device='cuda',dtype=w.dtype)
   stable.lengths.set((1,)*b)
   def original():return torch.cat([torch.nn.functional.linear(t,w) for t in x.split(1)])
   def candidate():return stable.linear(x,p)
   assert torch.equal(original(),candidate())
   arms=[('serial',original),('bmm',candidate)]
   if profile:
    for name,fn in arms:
     with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as tr:fn()
     tr.export_chrome_trace('kernel_trace.json')
     for r in json.load(open('kernel_trace.json'))['traceEvents']:
      if r.get('cat')=='kernel':out.writerow([n,b,name,r['args']['grid'],r['args']['block'],r['name']])
    continue
   for _,fn in arms:
    for _ in range(20):fn()
   torch.cuda.synchronize()
   for j in range(15):
    for name,fn in arms[::1 if j%2==0 else -1]:
     a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     a.record()
     for _ in range(30):fn()
     z.record();z.synchronize()
     out.writerow([n,b,name,j,1000*a.elapsed_time(z)/30])
