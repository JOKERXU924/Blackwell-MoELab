from weights import weights,torch,F
import json
with open('raw/router_check.jsonl','w') as log:
 for i in (0,7,15):
    gate,_,_=weights(i)
    for t in (5,17,65):
        c=torch.load(f'raw/capture{t}.pt',weights_only=True,map_location='cuda')[i]
        r=c['router']
        def ids(z):return z.argsort(dim=-1,descending=True,stable=True)[:,:8]
        for flag in (False,True):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag
            v=F.linear(c['x'],gate)
            print(json.dumps(dict(layer=i,t=t,reduced=flag,max_abs=(v-r).abs().max().item(),
               changed_logits=(v!=r).sum().item(),slot_diff=(ids(v)!=ids(r)).sum().item(),
               membership_diff=(ids(v).sort(1).values!=ids(r).sort(1).values).any(1).sum().item())),file=log)
