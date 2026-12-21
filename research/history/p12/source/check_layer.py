from datetime import timedelta
import torch,os,json,sys,torch.distributed as dist
from weights import weights
from metrics import measure
from moelab_ep.owner import local,Arena
from moelab_ep.base import execute
from pathlib import Path
r=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(r)
dist.init_process_group('nccl',timeout=timedelta(seconds=60),device_id=torch.device('cuda',r))
tp=dist.new_group([0,1],backend='nccl',timeout=timedelta(seconds=5))
if len(sys.argv)>1:
    z=torch.ones(1,device="cuda")
    dist.all_reduce(z,group=tp)
    torch.cuda.synchronize()
    print("primed",r,sys.argv[1],flush=True)
    if r==1:
        if sys.argv[1]=='crash':os._exit(42)
        import time
        time.sleep(25)
        os._exit(43)
    else:
        dist.all_reduce(z,group=tp)
        torch.cuda.synchronize()
    raise RuntimeError('unexpected success')
log=open(f'raw/check{r}.jsonl','w')
arena=Arena(True)
seq=0
for i in (0,7,15):
    gate,a,b=weights(i)
    sl=slice(r*32,(r+1)*32)
    for n in (5,17,65):
        data=torch.load(f'../p11/raw/capture{n}.pt',weights_only=True,map_location='cuda')[i]
        for case in (['real','left','right','split','skew','empty'] if i==0 else ['real']):
            x=data['x'].clone()
            router=data['router'].clone()
            if case=='left':router[:,32:]=-100
            if case=='right':router[:,:32]=-100
            if case=='split':
                router.fill_(-100)
                router[:,::8]=torch.arange(8,device='cuda').bfloat16()
            if case=='skew':
                router[:,32:]=-100
                router[-1,32]=100
            if case=='empty':x=x[:0];router=router[:0]
            ref=execute(x,router,a,b,8) if len(x) else x.clone()
            for repeat in range(3):
                pool=Arena(False) if repeat==0 else arena
                y,c=local(x,router,a[sl],b[sl],r,pool,True)
                # Same sequence even when a rank has no branches. Empty global step uses zero sentinel.
                buf=y if y.numel() else torch.zeros(1,dtype=x.dtype,device=x.device)
                dist.all_reduce(buf,group=tp)
                err=measure(y,ref,'layer') if len(x) else {'pass':y.numel()==0}
                if case=='real':assert measure(y,data['y'],'layer')['pass']
                print(json.dumps(dict(seq=seq,rank=r,case=case,repeat=repeat,layer=i,n=len(x),counts=c.tolist(),
                      error=err,payload=buf.nbytes,group='tp',op='all_reduce')),file=log,flush=True)
                assert err['pass'],err
                seq+=1
    del a,b
dist.destroy_process_group(tp)
dist.destroy_process_group()
print('PASS',r,seq)
