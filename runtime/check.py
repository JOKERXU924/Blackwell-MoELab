"""Compare packed dynamic execution with per-request teacher forcing."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np

def launch(binary,model,mode,config,folder):
    p=subprocess.Popen([str(binary),str(model),mode,*map(str,config)],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,text=True,cwd=folder)
    ready=json.loads(p.stdout.readline())
    assert ready["free"]==config[0]
    def ask(op,**params):
        print(json.dumps(dict(op=op,**params)),file=p.stdin,flush=True)
        return json.loads(p.stdout.readline())
    return p,ask

def collect(binary,model,mode,d):
    p,ask=launch(binary,model,mode,[8,4,9,3,5],d)
    state=ask("state")
    moe=state["model"]=="olmoe"
    layers,vocab,width=(16,50304,2048) if moe else (28,151936,1024)
    assert "error" in ask("submit",id="x",tokens=[vocab],max_tokens=1)
    assert "error" in ask("submit",id="x",tokens=[1]*33,max_tokens=1)
    histories={}
    def add(name,ids,n,off=0):
        r=ask("submit",id=name,tokens=ids,max_tokens=n,ignore_eos=True,offset=off)
        histories[r["generation"]]=[list(ids),off]
        return r
    a=add("a",[17,15,14499,404,253],4)
    b=add("b",[7,9,2,27,54,108,6],5)
    assert "error" in ask("submit",id="a",tokens=[5],max_tokens=1)
    samples=[]
    mixed=queued=False
    for step in range(30):
        if step==1:
            ask("cancel",**b)
            add("b",[30,24,66],3,5)
            assert "error" in ask("cancel",**b)
            add("c",[55,32,17,18,33,21,76,100,8],3)
            add("d",[2,44,7],3)
        r=ask("tick",trace=True)
        if not r["events"]:break
        assert r["rows"]<=9
        mixed |= len({e["phase"] for e in r["events"]})==2
        queued |= r["state"]["waiting"]>0
        logits=np.fromfile(d/"logits.f32","<f4").reshape(-1,vocab)
        kv=np.fromfile(d/"kv.f32","<f4")
        seen=set()
        start=pos=0
        for e in r["events"]:
            n=e["count"]
            ids,offset=histories[e["generation"]]
            end=e["committed"]
            assert len(e["pages"])==(end+3)//4 and not seen.intersection(e["pages"])
            seen.update(e["pages"])
            size=layers*2*width*end
            samples.append((e["id"],ids[:end],offset,logits[start:start+n],kv[pos:pos+size].reshape(layers,2,end,width)))
            pos+=size
            start+=n
            if "token" in e:
                assert e["token"]==int(logits[start-1].argmax()) and end==len(ids)
                ids.append(e["token"])
        assert pos==len(kv) and start==len(logits)
        if moe:assert len(r["routes"])==16 and all(sum(x)==8*r["rows"] for x in r["routes"])
    state=ask("state")
    assert mixed and queued and state["free"]==8 and state["reserved"]==0
    p.stdin.close()
    assert p.wait()==0
    return state,samples

def reference(model,samples,moe,fmt=None):
    import torch
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_grad_enabled(False)
    m=AutoModelForCausalLM.from_pretrained(str(model),dtype=torch.float32,
        attn_implementation="eager",local_files_only=True).cuda().eval()
    if fmt:
        from formats import install
        install(m,model,fmt)
    rows=[]
    cache={}
    for name,ids,off,logits,kv in samples:
        seq=(name,off)
        past=cache.get(seq)
        x=torch.tensor([ids[-len(logits):]],device="cuda")
        pos=torch.arange(len(ids)-len(logits),len(ids),device="cuda")[None]+off
        out=m(input_ids=x,position_ids=pos,past_key_values=past,use_cache=True)
        cache[seq]=out.past_key_values
        z=out.logits[0].cpu().numpy()
        ref=np.stack([[t.transpose(1,2).contiguous().view(len(ids),-1).cpu().numpy() for t in (l.keys,l.values)] for l in out.past_key_values.layers])
        assert ref.shape==kv.shape and z.shape==logits.shape
        def stats(x,y,atol,rtol):
            assert np.isfinite(x).all() and np.isfinite(y).all()
            diff=np.abs(x-y)
            return [float(diff.max()),int((diff>atol+rtol*np.abs(y)).sum())]
        rows.append(dict(id=name,n=len(ids),logits=stats(logits,z,2e-4,5e-5),kv=stats(kv,ref,5e-5,3e-5),
             top1=int((logits.argmax(-1)!=z.argmax(-1)).sum())))
    return rows

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",type=Path)
    ap.add_argument("--binary",type=Path,default=Path("build/dynamic"))
    ap.add_argument("--mode",default="fp32")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--same-format",action="store_true")
    args=ap.parse_args()
    if args.same_format and args.mode=="fp32":ap.error("fp32 already uses FP32 reference")
    with tempfile.TemporaryDirectory() as d:
        state,samples=collect(args.binary.resolve(),args.model.resolve(),args.mode,Path(d))
    print(state,len(samples),flush=True)
    rows=reference(args.model,samples,state["model"]=="olmoe",args.mode if args.same_format else None)
    totals={k:sum(x[k][1] for x in rows) for k in ["logits","kv"]}
    totals["top1"]=sum(x["top1"] for x in rows)
    args.out.write_text(json.dumps(dict(state=state,rows=rows,outside=totals,reference=args.mode if args.same_format else "fp32"),indent=2))
    print(totals)
    if any(totals.values()):raise SystemExit(4)
