"""Run inside the TRT environment. Full vocabulary decode logits and timing are separate."""
import json,sys,time,os
from pathlib import Path
import torch
from trt_worker import Worker
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2])
out.mkdir(exist_ok=True)
probe=len(sys.argv)>3
worker=Worker(root,"tensorrt",4,probe)
def generate(ids,count):
    p=worker.params(top_k=1,temperature=1.,max_tokens=count,ignore_eos=True,detokenize=False,
        return_generation_logits=probe)
    res=worker.model.generate(ids,sampling_params=[p]*len(ids),use_tqdm=False)
    assert len(res)==len(ids) and all(len(r.outputs[0].token_ids)==count for r in res)
    return res
try:
    inputs=json.loads((out/"tokens.json").read_text())["ids"]
    if probe:
        prompt=inputs[:32]
        r=generate([prompt],8)[0].outputs[0]
        (out/"trt-trace.json").write_text(json.dumps(dict(ids=prompt,tokens=list(r.token_ids))))
        x=r.generation_logits
        assert x is not None
        print("generated logits",x.shape,flush=True)
        x=x.reshape(-1,x.shape[-1]).float().cpu()
        assert x.shape==(8,151936) and torch.isfinite(x).all()
        x.numpy().tofile(out/"generation.f32")
    else:
        with (out/"trt-times.jsonl").open("w") as f:
            for length,count in [(16,32),(128,8),(128,32)]:
                for b in (1,2,4):
                    ids=[inputs[i:i+length] for i in range(b)]
                    for repeat in range(-2,7):
                        begin=time.perf_counter_ns()
                        res=generate(ids,count)
                        ms=(time.perf_counter_ns()-begin)/1e6
                        f.write(json.dumps(dict(length=length,count=count,batch=b,repeat=repeat,ms=ms,
                            output=[list(r.outputs[0].token_ids) for r in res]))+"\n")
                        f.flush()
finally:
    worker.model.shutdown()
