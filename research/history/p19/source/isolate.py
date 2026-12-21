"""Local CPU reference checks at the *native* input of each operator, not an engine."""
import argparse
import csv
import json
from pathlib import Path
import torch
from compare import hf, compare, check, sha256, SPEC


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    check(sha256(Path(hf.__file__))==SPEC["modeling_sha256"],"source mismatch")
    model=hf.Qwen3ForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.float32,attn_implementation="eager").eval()
    cases=json.loads((args.native/"results.json").read_text())["teachers"]
    rows=[]
    for name,case in cases.items():
        for seg in case["segments"]:
            s,e=seg["start"],seg["end"]
            table=case["tensors"][str(s)]
            def read(k):
                rec=table[k]
                path=args.native/name/rec["file"]
                return torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.float32).reshape(rec["shape"])
            for i,layer in enumerate(model.model.layers):
                p=f"layer{i:02d}."
                def test(key,ref,kind):
                    rows.append([name,s,p+key,kind,*compare(ref.numpy(),read(p+key).numpy(),kind)])
                x=read(f"layer{i-1:02d}.output" if i else "embedding")
                test("input_norm",layer.input_layernorm(x),"norm")
                a=layer.self_attn
                u=read(p+"input_norm")
                for k in ("q_proj","k_proj","v_proj"):
                    test(k,getattr(a,k)(u),"projection")
                for k in ("q","k"):
                    t=read(p+k+"_proj").view(1,e-s,-1,128)
                    test(k+"_norm",getattr(a,k+"_norm")(t),"norm")
                test("o_proj",a.o_proj(read(p+"attention_context")),"projection")
                test("post_attention_norm",layer.post_attention_layernorm(read(p+"attention_residual")),"norm")
                v=read(p+"post_attention_norm")
                for k in ("gate_proj","up_proj"):
                    test(k,getattr(layer.mlp,k)(v),"mlp")
                test("down_proj",layer.mlp.down_proj(read(p+"swiglu")),"mlp")
                if s==0:
                    mask=torch.full((1,1,e,e),torch.finfo(torch.float32).min).triu(1)
                    pair=(read("rope.cos"),read("rope.sin"))
                    test("output",layer(x,attention_mask=mask,position_embeddings=pair),"hidden")
    with args.out.open("x") as f:
        w=csv.writer(f)
        w.writerow("case start tensor kind elements failed max_abs max_excess worst_index ref actual atol rtol".split())
        w.writerows(rows)
    print(torch.__version__,len(rows),"checks,",sum(r[5]>0 for r in rows),"out of tolerance")
    if any(r[5] for r in rows):
        raise SystemExit(1)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("model","native","out"):
        ap.add_argument(k,type=Path)
    run(ap.parse_args())
