from weights import *
from metrics import limits
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk,fused_experts
import time
g,w1,w2=weights(0)
def native(x):
    w,i,_=fused_topk(x,F.linear(x,g),8,False)
    return fused_experts(x,w1,w2,w,i,global_num_experts=64,inplace=False)
def custom(x):
    return execute(x,F.linear(x,g),w1,w2,8)
log=open('raw/layer_time.jsonl','w')
for n in [1,5,17,65]:
    c=torch.load(f'raw/capture{max(n,5)}.pt',map_location='cuda',weights_only=True)[0]
    x=c['x'][:n]
    assert measure(custom(x),native(x),'layer')['pass']
    for j in range(-limits['warmup'],limits['repeats']):
        pair=[native,custom]
        if j%2:pair.reverse()
        for f in pair:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t=time.perf_counter_ns()
            start.record()
            y=f(x)
            end.record()
            torch.cuda.synchronize()
            wall=(time.perf_counter_ns()-t)/1e6
            print(json.dumps(dict(t=n,fn=f.__name__,round=j,event=start.elapsed_time(end),wall=wall)),file=log,flush=True)
print('PASS')
