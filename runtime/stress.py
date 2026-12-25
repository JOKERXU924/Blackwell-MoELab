import asyncio,json,sys,tempfile,os
from pathlib import Path
from control import Supervisor
from check import launch

def generations(binary,model,folder):
    p,ask=launch(binary,model,"fp32",[64,4,16,3,8],folder)
    results=[]
    for draft in (0,5):
        prompts=[[17,15]*6,[1,2,3]*3,[444,333,222,111]]
        for i,pr in enumerate(prompts):ask("submit",id=str(i),tokens=pr,max_tokens=24,draft=draft,ignore_eos=True)
        output=[[],[],[]]
        stats=[0,0,0]
        for _ in range(64):
            r=ask("tick")
            for e in r["events"]:
                i=int(e["id"])
                output[i]+=e.get("tokens",[])
                for j,k in enumerate(["proposed","accepted","rollback"]):stats[j]+=e[k]
                if output[i]:assert e["committed"]==len(prompts[i])+len(output[i])-1
            if not r["state"]["active"]:break
        assert r["state"]["free"]==64 and all(len(x)==24 for x in output)
        print("draft",draft,stats,flush=True)
        results.append(output)
    p.stdin.close()
    assert p.wait()==0
    assert results[0]==results[1] and stats[0]>0
    return results[0][0]

async def restart(cmd,folder,gold):
    devices=os.getenv("MOELAB_TEST_FAILOVER","").split(",") if os.getenv("MOELAB_TEST_FAILOVER") else []
    s=Supervisor(cmd,folder/"test.sqlite",devices)
    job=dict(id="test",tokens=[17,15]*6,max_tokens=24,ignore_eos=True)
    s.create(job)
    s.create(job)
    for i in range(5):await s.iteration()
    old=s.job("test")["tokens"]
    assert 0<len(old)<24
    s.worker.kill()
    await s.worker.wait()
    task=asyncio.create_task(s.loop())
    for _ in range(400):
        if s.job("test")["status"]=="length":break
        await asyncio.sleep(.1)
    assert s.job("test")["tokens"]==gold and s.restarts==1
    if devices:
        assert len(devices)==2 and devices[0]!=devices[1] and s.device==devices[1]
        print("cold failover",devices[0],s.device,flush=True)
    print("recovered",len(old),len(gold),s.restarts,flush=True)
    task.cancel()
    try:await task
    except asyncio.CancelledError:pass
    s.create(dict(job,id="persist"))
    for _ in range(5):await s.iteration()
    prefix=s.job("persist")["tokens"]
    assert prefix==gold[:len(prefix)] and 0<len(prefix)<len(gold)
    s.worker.kill()
    await s.worker.wait()
    s.db.close()
    s.lock.close()
    s=Supervisor(cmd,folder/"test.sqlite")
    assert s.job("persist")["status"]=="active"
    for _ in range(40):
        await s.iteration()
        if s.job("persist")["status"]=="length":break
    assert s.job("persist")["tokens"]==gold
    print("reopened",len(prefix),len(gold),flush=True)
    s.create(dict(job,id="cancel"))
    s.cancel("cancel")
    assert s.job("cancel")["status"]=="cancelled"
    await s.stop()
    s.db.close()
    s.lock.close()

if __name__=="__main__":
    binary=Path("build/dynamic").resolve()
    model=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        gold=generations(binary,model,folder)
        asyncio.run(restart([str(binary),str(model),"fp32","64","4","16","3","8"],folder,gold))
