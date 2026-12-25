"""Two ranks, one GPU each. Native P→host staging→NCCL GPU transfer→host staging→native D."""
import argparse,os,subprocess,tempfile,json,hashlib,sys
from pathlib import Path
from datetime import timedelta
from time import perf_counter_ns
from check import launch

def counters(dev):
    root=Path("/sys/class/infiniband")
    if not dev or ":" not in dev:raise RuntimeError("BLOCKED: set MOELAB_HCA=device:port")
    name,num=dev.split(":")
    if name not in [p.name for p in root.iterdir()] or not num.isdigit():raise RuntimeError("BLOCKED: missing HCA")
    port=root/name/"ports"/num
    if "ACTIVE" not in (port/"state").read_text():raise RuntimeError("BLOCKED: inactive port")
    return [int((port/"counters"/f"port_{op}_data").read_text())*4 for op in ("xmit","rcv")]

def worker(args,d,dist,torch):
    rank=dist.get_rank()
    assert dist.get_world_size()==2
    local=int(os.environ["LOCAL_RANK"])
    if args.rdma:
        identity=hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).digest()
        mine=torch.tensor(list(identity),device="cuda",dtype=torch.int32)
        peers=[torch.empty_like(mine) for _ in range(2)]
        dist.all_gather(peers,mine)
        if torch.equal(*peers):raise RuntimeError("BLOCKED: same host")
    root=args.model.resolve()
    spec=json.loads((Path(__file__).resolve().parent.parent/"engine/spec.json").read_text())
    for name,value in spec["files"].items():
        h=hashlib.sha256()
        with (root/name).open("rb") as f:
            for b in iter(lambda:f.read(1<<20),b""):h.update(b)
        if h.hexdigest()!=value:raise ValueError("revision")
    ids=[17,15,14499,404,253,1563,1650,15,329]
    job=dict(id="pd",tokens=ids,max_tokens=8,ignore_eos=True)
    elements=28*2*1024*len(ids)
    # Process-local visibility for the C++ child, after the Python CUDA context opened.
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"]=visible.split(",")[local] if visible else str(local)
    p,ask=launch(args.binary.resolve(),root,"fp32",[32,4,16,2,12],d)
    try:
        if rank==0:
            ask("submit",**job)
            first=ask("tick",trace=True)["events"][0]["token"]
            kv=torch.from_file(str(d/"kv.f32"),size=elements,dtype=torch.float32).cuda()
            digest=list(hashlib.sha256((d/"kv.f32").read_bytes()).digest())
            meta=torch.tensor([first]+digest,device="cuda",dtype=torch.int32)
        else:
            kv=torch.empty(elements,device="cuda")
            meta=torch.empty(33,device="cuda",dtype=torch.int32)
        dist.broadcast(meta,0)
        dist.barrier()
        torch.cuda.synchronize()
        before=counters(args.dev) if args.rdma else None
        start=perf_counter_ns()
        if rank==0:dist.send(kv,1)
        else:dist.recv(kv,0)
        torch.cuda.synchronize()
        elapsed=(perf_counter_ns()-start)/1e6
        first,*digest=meta.tolist()
        if rank==1:
            raw=kv.cpu().numpy().tobytes()
            assert list(hashlib.sha256(raw).digest())==digest
            (d/"received.f32").write_bytes(raw)
            assert ask("restore",first=first,**job)["committed"]==len(ids)
        output=[first]
        while len(output)<8:
            event=ask("tick")["events"][0]
            assert event["phase"]=="decode" and event["count"]==1
            output+=event["tokens"]
        assert ask("state")["free"]==32
        gold=torch.tensor(output,device="cuda")
        dist.broadcast(gold,0)
        assert gold.tolist()==output
        if args.rdma:
            after=counters(args.dev)
            assert after[rank]-before[rank]>=elements*4
        print(json.dumps(dict(rank=rank,bytes=elements*4,ms=elapsed,tokens=output,
             path="NCCL IB" if args.rdma else "local NCCL",recomputed_prompt=0)),flush=True)
    finally:
        p.stdin.close()
        if p.wait(timeout=30)!=0:raise RuntimeError("worker failed")

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("model",type=Path)
    a.add_argument("--binary",type=Path,default=Path("build/dynamic"))
    a.add_argument("--rdma",action="store_true")
    args=a.parse_args()
    args.dev=os.environ.get("MOELAB_HCA")
    if args.rdma:
        counters(args.dev)
        if os.environ.get("LOCAL_WORLD_SIZE")!="1":sys.exit("BLOCKED: one process per node")
        os.environ.update(NCCL_NET="IB",NCCL_IB_DISABLE="0",NCCL_IB_HCA="="+args.dev,NCCL_DEBUG="INFO")
    elif os.environ.get("LOCAL_WORLD_SIZE")!="2":
        sys.exit("Use torch.distributed.run --standalone --nproc-per-node 2")
    import torch,torch.distributed as dist
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",timeout=timedelta(seconds=120))
    try:
        with tempfile.TemporaryDirectory() as folder:worker(args,Path(folder),dist,torch)
    finally:dist.destroy_process_group()
