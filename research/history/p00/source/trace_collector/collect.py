from trace_collector.model import load, prompts, t
import pathlib, json
import os, time, sys

layers, decode = map(int, sys.argv[1:])
assert layers == 27 or decode == 0
out = pathlib.Path(os.environ["OUT"])
model = load(layers)
data = prompts()
stack = model.model if layers == 27 else model
buf = []


def capture(i):
    def hook(module, args, pair):
        ids, w = pair
        buf.append((time.time_ns(), i, ids.detach(), w.detach()))

    return hook


handles = [
    l.mlp.gate.register_forward_hook(capture(i))
    for i, l in enumerate(stack.layers)
    if i
]
with t.inference_mode(), open(out / "trace.jsonl", "x") as f:
    for bs in (1, 2):
        for start in range(0, len(data), bs):
            seqs = [x[1] for x in data[start : start + bs]]
            pad = max(map(len, seqs))
            x = t.tensor([[100001] * (pad - len(s)) + s for s in seqs], device=1)
            mask = x.ne(100001).long()
            kv = None
            for step in range(decode + 1):
                pos = mask.cumsum(-1).sub(1).clamp_min(0)[:, -x.shape[1] :]
                y = model(
                    x,
                    attention_mask=mask,
                    position_ids=pos,
                    past_key_values=kv,
                    use_cache=True,
                )
                kv = y.past_key_values
                assert len(buf) == layers - 1
                tokens = x.tolist()
                for stamp, i, ids, w in buf:
                    rows = ids.view(bs, -1, 6).tolist()
                    weights = w.view(bs, -1, 6).tolist()
                    for b, seq in enumerate(seqs):
                        for j in range(0 if step else pad - len(seq), x.shape[1]):
                            e = rows[b][j]
                            assert len(set(e)) == 6 and 0 <= min(e) <= max(e) < 64
                            print(
                                json.dumps(
                                    dict(
                                        batch_size=bs,
                                        batch_id=start // bs,
                                        request_id=start + b,
                                        task=data[start + b][0],
                                        token_id=tokens[b][j],
                                        position=len(seq) + step - 1
                                        if step
                                        else j - pad + len(seq),
                                        step=step,
                                        layer_id=i,
                                        expert_ids=e,
                                        routing_weights=weights[b][j],
                                        timestamp_ns=stamp,
                                    ),
                                    allow_nan=False,
                                ),
                                file=f,
                            )
                buf.clear()
                if layers == 27:
                    x = y.logits[:, -1].argmax(-1, keepdim=True)
                mask = t.cat((mask, t.ones_like(mask[:, :1])), 1)
            print(bs, start, "ok", flush=True)
for h in handles:
    h.remove()
