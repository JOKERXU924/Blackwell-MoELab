"""Loopback HTTP checks, real CUDA worker, durable replay and page boundary tests."""
import sys,tempfile,json,asyncio
from pathlib import Path
import numpy as np
from aiohttp.test_utils import TestServer,TestClient
from control import Supervisor,app_for
from check import launch

async def webcheck(folder,cmd):
    key="local-only-test"
    s=Supervisor(cmd,folder/"ui.sqlite")
    async with TestClient(TestServer(app_for(s,key))) as c:
        assert (await c.get("/state")).status==401
        assert (await c.get("/")).status==200
        headers={"Authorization":"Bearer "+key}
        async def req(method,url,**opts):
            return await c.request(method,url,headers=headers,**opts)
        sample="Hello 5090"
        encoded=await (await req("POST","/tokenize",json={"text":sample})).json()
        assert encoded["tokens"]
        assert (await (await req("POST","/tokenize",json=encoded)).json())["text"]==sample
        body=dict(id="alpha",tokens=[17,15,14499,404,253],max_tokens=4)
        for _ in range(2):assert (await req("POST","/jobs",json=body)).status==200
        assert (await req("POST","/jobs",json=dict(body,max_tokens=5))).status==400
        assert (await req("POST","/jobs",json=dict(body,id="beta",max_tokens=100))).status==200
        assert (await (await req("DELETE","/jobs/beta")).json())["status"]=="cancelled"
        for i in range(600):
            resp=await (await req("GET","/jobs/alpha")).json()
            if resp["status"]=="length":break
            await asyncio.sleep(.1)
        assert len(resp["tokens"])==4
        stats=await (await req("GET","/state")).json()
        assert stats["metrics"]["outputs"]==4 and len(stats["history"])==4
        if stats["state"]["model"]=="olmoe":
            routes=stats["history"][0]["routes"]
            assert len(routes)==16 and all(len(x)==64 and sum(x)==40 for x in routes)
        print("HTTP PASS",stats["state"]["model"],resp["tokens"],flush=True)
    after=Supervisor(cmd,folder/"ui.sqlite")
    assert after.job("alpha")==resp
    after.db.close();after.lock.close()

def boundary(folder,binary,model):
    ids=[(j*313)%9999 for j in range(133)]
    def trial(size):
        p,ask=launch(binary,model,"fp32",[48,size,32,2,27],folder)
        ask("submit",id="first",tokens=ids,max_tokens=4,ignore_eos=True)
        ask("submit",id="other",tokens=ids[:13],max_tokens=2)
        results=[]
        for _ in range(12):
            x=ask("tick",trace=True)
            results.append((np.fromfile(folder/"kv.f32",dtype="f"),np.fromfile(folder/"logits.f32",dtype="f")))
            if not x["state"]["active"]:break
        assert x["state"]["free"]==48
        p.stdin.close()
        assert p.wait()==0
        return results
    a=trial(4)
    b=trial(17)
    assert len(a)==len(b)
    for pair1,pair2 in zip(a,b):
        for x,y in zip(pair1,pair2):np.testing.assert_array_equal(x,y)
    print("page sizes 4 and 17, S=133, bitwise KV and logits",len(a))

if __name__=="__main__":
    binary=Path("build/dynamic").resolve()
    model=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        asyncio.run(webcheck(folder,[str(binary),str(model),"fp32","64","4","16","3","8"]))
        if len(sys.argv)>2:boundary(folder,binary,model)
