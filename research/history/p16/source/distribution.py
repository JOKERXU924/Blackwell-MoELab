import torch,json
from types import SimpleNamespace
from vllm.v1.sample.rejection_sampler import rejection_sample
torch.manual_seed(50716)
b=256
n=b*128
target=torch.load('raw/native_ng.pt',weights_only=True)['partial'][5]
p=(target.cuda().float()/.8).softmax(0)
keys=p.topk(8).indices
params=SimpleNamespace(all_greedy=False,all_random=True,temperature=torch.full((b,),.8,device='cuda'),generators={})
probs=p.repeat(b,1)
out=[]
for token in [keys[0],keys[1],15]:
    d=torch.full((b,),int(token),dtype=torch.int32,device='cuda')
    cu=torch.arange(1,b+1,dtype=torch.int32,device='cuda')
    bonus=torch.zeros((b,1),dtype=torch.int32,device='cuda')
    ys=torch.cat([rejection_sample(d,[1]*b,1,cu,None,probs,bonus,params) for _ in range(n//b)])
    assert ((ys[:,1]==0)==(ys[:,0]==int(token))).all()
    hist=torch.bincount(ys[:,0].long(),minlength=len(p)).double()/n
    q=p.double()
    def group(v):return torch.cat((v[keys],(v.sum()-v[keys].sum()).view(1)))
    a,h=group(q),group(hist)
    out.append(dict(draft=int(token),n=n,accepted=int((ys[:,1]==0).sum()),keys=keys.tolist(),expected=a.tolist(),observed=h.tolist(),tv=float((a-h).abs().sum()/2),max_abs_z=float(((a-h)/((a*(1-a)/n).sqrt())).abs().max())))
json.dump(out,open('residual.json','w'),indent=2)
print([(r['draft'],r['tv'],r['max_abs_z']) for r in out])
