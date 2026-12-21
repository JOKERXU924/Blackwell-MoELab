"""Two independent compute streams per rank, one ordered TP consumer."""
import torch,os,json,torch.distributed as dist
from datetime import timedelta
from moelab_ep.owner import local,Arena
from moelab_ep.base import execute
from weights import weights
from metrics import measure
r=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(r)
dist.init_process_group('nccl',timeout=timedelta(seconds=60),device_id=torch.device('cuda',r))
tp=dist.new_group([0,1],backend='nccl',timeout=timedelta(seconds=30))
pool=Arena(True)
streams=[torch.cuda.Stream() for _ in range(2)]
main=torch.cuda.current_stream()
_,a,b=weights(7)
sl=slice(r*32,r*32+32)
cache={}
for t in (5,17,65):
    c=torch.load(f'../p11/raw/capture{t}.pt',weights_only=True,map_location='cuda')[7]
    x=c['x']
    cache[t]=(x,c['router'],execute(x,c['router'],a,b,8))
with pool.lease(x,8):
    try:
        with pool.lease(x,8):raise AssertionError('overlapping lease allowed')
    except RuntimeError as e:assert 'overlapping' in str(e)
for s in streams:s.wait_stream(main)
jobs=[]
for i in range(60):
    t=[65,5,17,65,17,5][i%6]
    s=streams[i%2]
    x,router,ref=cache[t]
    with torch.cuda.stream(s):
        y=local(x,router,a[sl],b[sl],r,pool)
        e=torch.cuda.Event()
        e.record()
    jobs.append((s,e,y,ref))
# Queue all producers before first consumption, forcing arena reuse with outstanding outputs.
for s,e,y,ref in jobs:
    main.wait_event(e)
    y.record_stream(main)
    dist.all_reduce(y,group=tp)
log=open(f'raw/streams{r}.jsonl','w')
for i,(s,e,y,ref) in enumerate(jobs):
    err=measure(y,ref,'layer')
    assert err['pass']
    print(json.dumps(dict(seq=i,stream=s.cuda_stream,n=y.shape[0],error=err)),file=log)
print('PASS',r,len(jobs),'cached pools',len(pool.cache),'allocations',pool.allocations,flush=True)
dist.destroy_process_group(tp)
dist.destroy_process_group()
