import torch as t, time, json, pathlib, os, hashlib
from transformers import GraniteMoeForCausalLM
from tokenizers import Tokenizer
from simulator.cache_simulator import replay

root = pathlib.Path("models/granite")
out = pathlib.Path(os.environ["OUT"])
print(hashlib.sha256((root / "list.json").read_bytes()).hexdigest())
t.manual_seed(42)
model = (
    GraniteMoeForCausalLM.from_pretrained(
        root, dtype=t.bfloat16, attn_implementation="eager"
    )
    .to(0)
    .eval()
)
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
buf = []


def hook(l):
    def save(mod, args, out):
        order, _, w, sizes, logits = out
        restored = t.empty_like(order)
        restored[order] = t.arange(32, device=0).repeat_interleave(
            t.tensor(sizes, device=0), output_size=order.numel()
        )
        gates = t.empty_like(w)
        gates[order] = w
        assert t.equal(restored.view(-1, 8), logits.topk(8, dim=1).indices)
        buf.append(
            (
                time.time_ns(),
                l,
                restored.view(-1, 8).tolist(),
                gates.view(-1, 8).tolist(),
            )
        )

    return save


for l, layer in enumerate(model.model.layers):
    layer.block_sparse_moe.router.register_forward_hook(hook(l))
rows = []
with t.inference_mode(), open(out / "trace.jsonl", "x") as f:
    for rid, line in enumerate(open("datasets/prompts.tsv")):
        task, p = line.strip().split("\t")
        x = t.tensor(
            [[0] + tok.encode(p.replace("\\n", "\n"), add_special_tokens=False).ids],
            device=0,
        )
        past = None
        pos = 0
        for step in range(9):
            y = model(x, past_key_values=past, use_cache=True)
            past = y.past_key_values
            assert len(buf) == 24
            for timestamp, l, ids, weights in buf:
                for j, token in enumerate(x[0].tolist()):
                    row = dict(
                        request_id=rid,
                        task=task,
                        batch_id=rid,
                        batch_size=1,
                        position=pos + j,
                        step=step,
                        layer_id=l,
                        token_id=token,
                        expert_ids=ids[j],
                        routing_weights=weights[j],
                        timestamp_ns=timestamp,
                    )
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=f)
            buf.clear()
            pos += x.shape[1]
            x = y.logits[:, -1].argmax(-1, keepdim=True)
        print(rid, "ok", flush=True)
summary = {}
for phase in ["prefill", "decode"]:

    def seq(l, train):
        return [
            e
            for r in rows
            if (r["request_id"] < 8) == train
            and r["layer_id"] == l
            and (train or (r["step"] == 0) == (phase == "prefill"))
            for e in r["expert_ids"]
        ]

    pairs = [(seq(l, False), seq(l, True)) for l in range(24)]
    summary[phase] = {
        p: [
            sum(replay(x, tr, k, p) for x, tr in pairs) / sum(len(x) for x, _ in pairs)
            for k in [4, 8, 16, 24, 32]
        ]
        for p in ["none", "fifo", "lru", "lfu", "static", "cost", "oracle"]
    }
print(summary)
json.dump(summary, open(out / "summary.json", "x"), indent=2)
