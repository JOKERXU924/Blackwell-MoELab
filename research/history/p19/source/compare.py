"""Offline reference only. Never invoked by the native executable."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers.models.qwen3 import modeling_qwen3 as hf
from export_weights import verify_snapshot, sha256

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT/"spec.json").read_text())
PLAN = json.loads((ROOT/"plan.json").read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(x, y, kind):
    check(x.shape == y.shape and x.dtype == y.dtype == np.float32, "shape or dtype")
    check(np.isfinite(x).all() and np.isfinite(y).all(), "NaN or Inf")
    a, r = SPEC["tolerance"]["F32"][kind]["short"]
    err = np.abs(x-y)
    bound = a+r*np.abs(x)
    bad = err > bound
    worst = np.unravel_index((err-bound).argmax(),x.shape)
    return [x.size, int(bad.sum()), float(err.max()), float((err-bound).max()),
            ":".join(map(str,worst)), float(x[worst]), float(y[worst]), a, r]


def reference_hooks(model, put):
    def tap(module, name, kind, before=False, index=None):
        def hook(mod, args, output):
            t = args[0] if before else output
            put(name, kind, t if index is None else t[index])
        module.register_forward_hook(hook)

    tap(model.model.embed_tokens,"embedding","embedding")
    tap(model.model.rotary_emb,"rope.cos","rope",index=0)
    tap(model.model.rotary_emb,"rope.sin","rope",index=1)
    for i, layer in enumerate(model.model.layers):
        p = f"layer{i:02d}."
        tap(layer.input_layernorm,p+"input_norm","norm")
        attn = layer.self_attn
        for name in ["q_proj","q_norm","k_proj","k_norm","v_proj","o_proj"]:
            tap(getattr(attn,name),p+name,"norm" if name.endswith("norm") else "projection")
        tap(attn.o_proj,p+"attention_context","attention",True)
        tap(attn,p+"attention","attention",index=0)
        tap(layer.post_attention_layernorm,p+"attention_residual","hidden",True)
        tap(layer.post_attention_layernorm,p+"post_attention_norm","norm")
        for name in ["gate_proj","up_proj","down_proj"]:
            tap(getattr(layer.mlp,name),p+name,"mlp")
        tap(layer.mlp.down_proj,p+"swiglu","mlp",True)
        tap(layer.mlp,p+"mlp","mlp")
        tap(layer,p+"output","hidden")
    tap(model.model.norm,"final_norm","norm")


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not args.diagnostic:
        check(sha256(ROOT/"spec.json")==PLAN["spec_sha256"], "P02 spec changed")
        check(transformers.__version__==SPEC["transformers"] and
              sha256(Path(hf.__file__))==SPEC["modeling_sha256"], "reference source mismatch")
        verify_snapshot(args.model,SPEC)
    check(sha256(ROOT/"plan.json")=="debb4025e8b6f40148dd17150b90dcd255c833ee8bd5e473d53fb9bc86cd9e18","unexpected plan")
    result=json.loads((args.native/"results.json").read_text())
    check(result["edges"]=="PASS" and result["revision"]==SPEC["revision"],"native checks")
    model=hf.Qwen3ForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.float32,attn_implementation="eager").to(args.device).eval()
    check(model.lm_head.weight is model.model.embed_tokens.weight,"untied head")
    refs={}
    def put(name,kind,x):
        refs[name]=(kind,x)
    reference_hooks(model,put)
    old = hf.apply_rotary_pos_emb
    def rotate(*a,**kw):
        q,k=old(*a,**kw)
        p=f"layer{len([s for s in refs if s.endswith('.q_rot')]):02d}."
        put(p+"q_rot","projection",q.transpose(1,2))
        put(p+"k_rot","kv",k.transpose(1,2))
        return q,k
    hf.apply_rotary_pos_emb=rotate
    rows=[]
    def ids(seq):
        return torch.tensor([seq],device=args.device,dtype=torch.long)
    for test in PLAN["teachers"]:
        name=test["name"]
        observed=result["teachers"][name]
        seq=test["input_ids"]
        check(observed["input_ids"]==seq and len(seq)<=32 and
              observed["offset"]==test["offset"],"teacher trajectory")
        cache=None
        previous={}
        check(len(observed["segments"])==len(test["segments"]),"segment count")
        for seg,meta in zip(test["segments"],observed["segments"],strict=True):
            s,e=seg["start"],seg["end"]
            check(meta==dict(start=s,end=e,cached_tokens=e),"cache or segment")
            check(seg["position_ids"]==list(range(test["offset"]+s,test["offset"]+e)),"position")
            refs.clear()
            out=model.model(input_ids=ids(seq[s:e]),position_ids=ids(seg["position_ids"]),
                attention_mask=ids([1]*e),past_key_values=cache,use_cache=True,output_attentions=True)
            cache=out.past_key_values
            check(cache.get_seq_length()==e and len(cache.layers)==28,"reference KV length")
            for i,layer in enumerate(cache.layers):
                p=f"layer{i:02d}."
                put(p+"key","kv",layer.keys)
                put(p+"value","kv",layer.values)
                for h in range(16):
                    put(p+"probs"+str(h),"attention",out.attentions[i][0,h])
            put("logits","logits",model.lm_head(out.last_hidden_state))
            actual=observed["tensors"][str(s)]
            check(set(refs)==set(actual),str(set(refs)^set(actual)))
            for key,(kind,t) in refs.items():
                entry=actual[key]
                x=t.cpu().numpy()
                y=np.fromfile(args.native/name/entry["file"],dtype="<f4").reshape(entry["shape"])
                if ".probs" in key:
                    check(np.all(np.triu(y,s+1)==0) and np.all(y>=0) and
                          np.max(abs(y.sum(axis=-1)-1))<1e-6,"causal probability")
                if kind=="kv" and key.endswith((".key",".value")):
                    if s:
                        check(np.array_equal(previous[key],y[:,:,:s]),"changed KV prefix")
                    previous[key]=y
                rows.append([name,s,key,kind,*compare(x,y,kind)])
            print(name,s,"cache",e,"logits max_abs",rows[-1][6],flush=True)
    g=PLAN["greedy"]
    tokens=[]
    for _ in range(g["max_new_tokens"]):
        pred=int(model(input_ids=ids(g["input_ids"]+tokens),use_cache=False).logits[0,-1].argmax())
        tokens.append(pred)
        if pred in g["eos_ids"]:
            break
    greedy=result["greedy"]
    check(greedy["cached_tokens"]==len(g["input_ids"])+len(tokens)-1,"greedy cache length")
    check(greedy["stop_reason"]==("eos" if tokens[-1] in g["eos_ids"] else "length"),"stop reason")
    print("greedy",greedy,"ref",tokens)
    target=args.output
    target.mkdir(parents=True,exist_ok=False)
    with (target/"errors.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow("case start tensor kind elements failed max_abs max_excess worst_index ref actual atol rtol".split())
        w.writerows(rows)
    status=dict(torch=torch.__version__,transformers=transformers.__version__,device=args.device,
        diagnostic=args.diagnostic,tensors=len(rows),failed_tensors=sum(r[5]>0 for r in rows),
        failed_elements=sum(r[5] for r in rows),elements=sum(r[4] for r in rows),
        greedy=greedy,reference_ids=tokens,mask_and_cache_prefix="PASS")
    (target/"summary.json").write_text(json.dumps(status,indent=2))
    print(status)
    return int(bool(status["failed_tensors"]) or tokens!=greedy["generated_ids"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","native","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--diagnostic",action="store_true")
    sys.exit(run(parser.parse_args()))
