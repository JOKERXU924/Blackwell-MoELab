"""OLMoE or MiMo eager TP1 correctness ablation. Never enabled by default."""
import torch
def install(r,s,c):
    old=s.schedule
    active=False
    def schedule():
        nonlocal active
        z=old()
        active=bool(z.scheduled_spec_decode_tokens)
        if active:assert len(z.num_scheduled_tokens)==1
        return z
    s.schedule=schedule
    def split(f):
        def run(x,*a,**kw):
            if not active:return f(x,*a,**kw)
            rows=[f(t,*a,**kw) for t in x.split(1)]
            if isinstance(rows[0],tuple):
                assert all(v[1] is None for v in rows)
                return torch.cat([v[0] for v in rows]),None
            return torch.cat(rows)
        return run
    for l in r.model.model.layers:
        linear=[l.self_attn.qkv_proj,l.self_attn.o_proj]
        linear+=([l.mlp.gate] if hasattr(l.mlp,'gate') else [l.mlp.gate_up_proj,l.mlp.down_proj])
        for m in linear:
            m.forward=split(m.forward)
    r.model.compute_logits=split(r.model.compute_logits)
    post=c.post_step
    def clear_stale(done):
        post(done)
        for q in s.requests.values():
            if q.num_computed_tokens+1+len(q.spec_token_ids)>=s.max_model_len:q.spec_token_ids=[]
    c.post_step=clear_stale
