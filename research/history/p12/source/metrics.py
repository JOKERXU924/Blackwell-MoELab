import json,torch
limits=json.load(open('limits.json'))
def measure(a,b,kind):
    assert a.shape==b.shape
    a,b=a.float(),b.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d=(a-b).abs()
    out=dict(max_abs=d.max().item(),mean_abs=d.mean().item(),
        relative_l2=(d.norm()/b.norm().clamp_min(1e-12)).item(),
        peak_scaled=(d.max()/b.abs().max().clamp_min(1e-12)).item(),
        cos_min=torch.nn.functional.cosine_similarity(a.flatten().double(),b.flatten().double(),dim=0).clamp(-1,1).item())
    rules=limits[kind]
    if 'atol' in rules:out['pass']=bool(torch.allclose(a,b,**rules))
    else:out['pass']=all(out[k]>=v if k=='cos_min' else out[k]<=v for k,v in rules.items())
    return out
