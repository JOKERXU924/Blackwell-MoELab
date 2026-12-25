"""Long-running mixed scheduling and failure injection with bounded jobs and a real GPU."""
import asyncio,json,os,random,sys,tempfile,time,subprocess
from pathlib import Path
from control import Supervisor
from check import launch

async def run(model,folder,seconds):
    binary=Path("build/dynamic").resolve()
    setup=[128,8,32,4,8]
    prompts=[[17,15]*6,[7,9,2,27,54,108,6],[17,15,14499,404,253],[30,24,66]]
    reference=[]
    p,ask=launch(binary,model,"fp32",setup,folder)
    for ids in prompts:
        ask("submit",id="solo",tokens=ids,max_tokens=16,ignore_eos=True)
        out=[]
        while len(out)<16:out+=ask("tick")["events"][0].get("tokens",[])
        reference.append(out)
    p.stdin.close()
    assert p.wait()==0
    cmd=[str(binary),str(model),"fp32",*map(str,setup)]
    s=Supervisor(cmd,folder/"state.sqlite")
    task=asyncio.create_task(s.loop())
    rng=random.Random(5090)
    completed=cancelled=epochs=failures=0
    t=time.monotonic()
    last=None
    try:
        while time.monotonic()-t<seconds or epochs<5:
            jobs={}
            for idx in range(rng.randint(5,12)):
                key=str(epochs)+"-"+str(idx)
                i=rng.randrange(len(prompts))
                cap=rng.randint(4,16)
                j=dict(id=key,tokens=prompts[i],max_tokens=cap,ignore_eos=True,draft=rng.choice([0,3,5]))
                s.create(j)
                s.create(j)
                jobs[key]=reference[i][:cap]
            s.cancel(key)
            deadline=time.monotonic()+80
            injected=False
            while True:
                await asyncio.sleep(.02)
                if task.done():await task
                assert time.monotonic()<deadline,"batch timeout"
                state=[s.job(k) for k in jobs]
                if not injected and epochs in (1,4,25,100) and any(r["status"]=="active" and r["tokens"] for r in state):
                    s.worker.kill()
                    injected=True
                if all(r["status"] not in ("queued","active") for r in state):break
            for result in state:
                if result["status"]=="cancelled":cancelled+=1
                else:
                    assert result["status"]=="length"
                    failures+=int(result["tokens"]!=jobs[result["id"]])
                    completed+=1
            assert not s.pending and s.latest["free"]==128 and s.latest["active"]==s.latest["reserved"]==s.latest["waiting"]==0
            epochs+=1
            if epochs%10==0 or epochs==1:
                used=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
                last=next(int(r.split(",")[1]) for r in used.splitlines() if int(r.split(",")[0])==s.worker.pid)
                print(json.dumps(dict(epoch=epochs,worker_mib=last,elapsed=time.monotonic()-t,free=128,restarts=s.restarts,failures=failures)),flush=True)
        print(json.dumps(dict(total=completed,cancelled=cancelled,epochs=epochs,elapsed=time.monotonic()-t,
            restarts=s.restarts,failures=failures,reference=reference)),flush=True)
        assert s.restarts>=2 and failures==0
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        s.db.close()
        s.lock.close()

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(run(Path(sys.argv[1]).resolve(),Path(tmp),int(sys.argv[2])))
