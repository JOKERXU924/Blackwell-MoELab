import os,torch,torch.distributed as dist,csv,statistics as st
from datetime import timedelta
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl',timeout=timedelta(seconds=60),device_id=torch.device('cuda',rank))
with open('transport_'+os.environ['CASE']+str(rank)+'.csv','x') as f:
 w=csv.writer(f)
 w.writerow(['rows','round','us'])
 for n in (4,8,192,199,512,519):
  x=torch.ones((n,8,2048),device='cuda',dtype=torch.bfloat16)*(rank+1)
  dist.all_reduce(x)
  assert (x==3).all()
  x.zero_()
  for i in range(6):dist.all_reduce(x)
  for i in range(12):
   dist.barrier()
   a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
   a.record()
   for j in range(20):dist.all_reduce(x)
   b.record()
   b.synchronize()
   w.writerow([n,i,a.elapsed_time(b)*50])
  f.flush()
dist.destroy_process_group()
