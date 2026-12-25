"""Optional TensorRT-LLM 1.0.0 worker. No simulated success or silent fallback."""
import argparse,json,sys,os
from pathlib import Path
from collections import OrderedDict
from importlib.metadata import version

class Worker:
    def __init__(self,model,backend,batch,gather=False):
        if version("tensorrt-llm")!="1.0.0":
            raise RuntimeError("adapter targets tensorrt-llm 1.0.0")
        os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"]="1"
        from tensorrt_llm import SamplingParams
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig
        if backend=="tensorrt":
            from tensorrt_llm._tensorrt_engine import LLM
        else:
            from tensorrt_llm import LLM
        self.params=SamplingParams
        self.mode=backend
        self.model=LLM(model=str(model),tensor_parallel_size=1,
                       gather_generation_logits=gather,kv_cache_config=KvCacheConfig(max_tokens=2048*batch),
                       trust_remote_code=False,dtype="bfloat16",max_batch_size=batch,max_seq_len=2048)
        if bool(self.model._on_trt_backend)!=(backend=="tensorrt"):
            self.model.shutdown()
            raise RuntimeError("unexpected backend")
        self.batch=batch
        self.jobs=OrderedDict()
        self.gen=0

    def status(self):
        return dict(model="TensorRT-LLM",mode=self.mode,waiting=len(self.jobs),active=0,free=None,pages=None)

    def run(self,j):
        op=j["op"]
        if op=="submit":
            name=j["id"]
            if name in self.jobs or j.get("offset") or j.get("draft") or j["max_tokens"]<1 or len(j["tokens"])+j["max_tokens"]>2048:
                return {"error":"unsupported job"}
            self.gen+=1
            self.jobs[name]=(self.gen,j)
            return dict(id=name,generation=self.gen)
        if op=="cancel":
            if self.jobs.get(j["id"],(-1,))[0]!=j["generation"]:return {"error":"stale generation"}
            del self.jobs[j["id"]]
        if op!="tick":return self.status()
        items=list(self.jobs.values())[:self.batch]
        if not items:return dict(events=[],state=self.status(),rows=0,routes=[])
        prompts=[v["tokens"] for g,v in items]
        sampling=[self.params(max_tokens=v["max_tokens"],top_k=1,temperature=1.,
            ignore_eos=v.get("ignore_eos",False),detokenize=False) for g,v in items]
        results=self.model.generate(prompts,sampling_params=sampling,use_tqdm=False)
        if len(results)!=len(items):raise RuntimeError("incomplete TRT batch")
        events=[]
        for (g,v),result in zip(items,results):
            ids=list(map(int,result.outputs[0].token_ids))
            if not 0<len(ids)<=v["max_tokens"]:raise RuntimeError("invalid token count")
            events.append(dict(id=v["id"],generation=g,tokens=ids,phase="generate",proposed=0,
                         accepted=0,rollback=0,finish="length" if len(ids)==v["max_tokens"] else "stop"))
            del self.jobs[v["id"]]
        return dict(events=events,state=self.status(),rows=sum(map(len,prompts)),routes=[])

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("model",type=Path)
    args.add_argument("backend",choices=["tensorrt","pytorch"])
    args.add_argument("batch",type=int,default=4,nargs="?")
    cfg=args.parse_args()
    # Keep protocol stdout independent from C++ and Python library logging.
    protocol=os.fdopen(os.dup(1),"w")
    os.dup2(2,1)
    worker=Worker(cfg.model.resolve(),cfg.backend,cfg.batch)
    try:
        print(json.dumps(worker.status()),file=protocol,flush=True)
        for line in sys.stdin:
            print(json.dumps(worker.run(json.loads(line))),file=protocol,flush=True)
    finally:
        worker.model.shutdown()
