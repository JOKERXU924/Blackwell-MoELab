"""Local single-owner supervisor. Only committed token IDs are client-visible."""
import argparse,asyncio,contextlib,fcntl,hmac,json,os,secrets,sqlite3,time
from pathlib import Path
from aiohttp import web
import signal,subprocess
from functools import partial

class Supervisor:
    def __init__(self,cmd,db,devices=()):
        self.devices=tuple(devices)
        if any(not d.isdecimal() for d in self.devices):raise ValueError('GPU ordinal required')
        self.device=None
        self.cmd=cmd
        self.lock=open(str(db)+".lock","a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.db=sqlite3.connect(db)
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute("pragma synchronous=FULL")
        self.db.execute("create table if not exists jobs(id text primary key, body text, output text, status text)")
        self.db.execute("create table if not exists meta(cmd text)")
        import hashlib
        digest=hashlib.sha256()
        for item in cmd:
            path=Path(item)
            files=[path] if path.is_file() else []
            if path.is_dir():
                files=sorted([*path.glob("*.safetensors"),*path.glob("*.json")])
            for source in files:
                digest.update(source.name.encode())
                with source.open("rb") as f:
                    for part in iter(lambda:f.read(1<<20),b""):digest.update(part)
        fingerprint=json.dumps([cmd,digest.hexdigest(),os.getenv("MOELAB_W4","auto"),bool(os.getenv("MOELAB_W4_UNPACK"))])
        row=self.db.execute("select cmd from meta").fetchone()
        if row and row[0]!=fingerprint:
            if json.loads(row[0])==json.loads(fingerprint)[:2] and not any(os.getenv(k) for k in ("MOELAB_W4","MOELAB_W4_UNPACK")):
                self.db.execute("update meta set cmd=?",(fingerprint,))
            else:
                raise RuntimeError("different engine configuration, use another DB")
        if not row:self.db.execute("insert into meta values(?)",(fingerprint,))
        self.db.commit()
        self.worker=None
        self.pending={}
        self.latest={}
        self.restarts=0
        self.broken=0
        self.healthy=False
        self.metrics={"ticks":0,"mixed":0,"outputs":0,"proposed":0,"accepted":0,"rollback":0}
        self.timeline=[]
    def create(self,job):
        ident=job["id"]
        body=json.dumps(job,sort_keys=True)
        old=self.db.execute("select body from jobs where id=?",(ident,)).fetchone()
        if old:
            if old[0]!=body:raise ValueError("idempotency conflict")
            return
        if self.db.execute("select count(*) from jobs where status in ('active','queued')").fetchone()[0]>=128:
            raise OverflowError
        with self.db:
            self.db.execute("insert into jobs values(?,?,?,?)",(ident,body,"[]","queued"))
    def job(self,ident):
        r=self.db.execute("select output,status from jobs where id=?",(ident,)).fetchone()
        return dict(id=ident,tokens=json.loads(r[0]),status=r[1]) if r else None
    def cancel(self,ident):
        with self.db:
            self.db.execute("update jobs set status='cancelled' where id=? and status in ('active','queued')",(ident,))
    async def stop(self):
        if self.worker and self.worker.returncode is None:
            with contextlib.suppress(ProcessLookupError):os.killpg(self.worker.pid,signal.SIGKILL)
            await self.worker.wait()
        self.worker=None
        self.healthy=False
        self.pending.clear()
        with self.db:self.db.execute("update jobs set status='queued' where status='active'")
    async def response(self):
        line=await asyncio.wait_for(self.worker.stdout.readline(),300 if not self.healthy else 120)
        if not line:raise ConnectionError("worker EOF")
        response=json.loads(line)
        if not isinstance(response,dict):raise RuntimeError('protocol')
        return response
    async def rpc(self,op,**data):
        self.worker.stdin.write((json.dumps(dict(op=op,**data))+"\n").encode())
        await self.worker.stdin.drain()
        return await self.response()
    async def iteration(self):
        if self.worker is None:
            await self.stop()
            child_env={k:v for k,v in os.environ.items() if k not in ("MOELAB_ADMIN_KEY","MOELAB_AUDIT")}
            if self.devices:
                self.device=self.devices[self.restarts%len(self.devices)]
                child_env['CUDA_VISIBLE_DEVICES']=self.device
            self.worker=await asyncio.create_subprocess_exec(*self.cmd,env=child_env,start_new_session=True,stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,limit=1<<20)
            self.latest=await self.response()
            self.healthy=True
        if self.worker.returncode is not None:raise ConnectionError
        for ident,gen in list(self.pending.items()):
            if self.job(ident)["status"]=="cancelled":
                result=await self.rpc("cancel",id=ident,generation=gen)
                if "error" in result:raise RuntimeError("cancel")
                self.latest=result
                del self.pending[ident]
        for ident,body,output in self.db.execute("select id,body,output from jobs where status='queued' order by rowid").fetchall():
            job=json.loads(body)
            prior=json.loads(output)
            job["tokens"]+=prior
            job["max_tokens"]-=len(prior)
            result=await self.rpc("submit",**job)
            with self.db:
                if "error" not in result:self.pending[ident]=result["generation"]
                self.db.execute("update jobs set status=? where id=? and status='queued'",
                                ("rejected" if "error" in result else "active",ident))
        if not self.pending:
            await asyncio.sleep(.025)
            return
        start=time.monotonic()
        step=await self.rpc("tick")
        self.latest=step["state"]
        with self.db:
            for e in step["events"]:
                ident=e["id"]
                if self.pending[ident]!=e["generation"]:raise RuntimeError("stale")
                done=e.get("finish")
                if done:del self.pending[ident]
                job=self.job(ident)
                if job["status"]!="active":continue
                tokens=e.get("tokens",[])
                self.db.execute("update jobs set output=?,status=? where id=?",
                    (json.dumps(job["tokens"]+tokens),done or "active",ident))
                self.metrics["outputs"]+=len(tokens)
                for k in ("accepted","proposed","rollback"):self.metrics[k]+=e[k]
        self.metrics["ticks"]+=1
        self.metrics["mixed"]+=int(len({e["phase"] for e in step["events"]})>1)
        self.timeline.append(dict(ms=round((time.monotonic()-start)*1000,2),rows=step["rows"],
            batch=len(step["events"]),routes=step["routes"],used=self.latest["pages"]-self.latest["free"] if self.latest["pages"] else None))
        self.timeline=self.timeline[-64:]
        self.broken=0
    async def loop(self):
        try:
            while True:
                try:
                    await self.iteration()
                except (OSError,ValueError,KeyError,RuntimeError,asyncio.TimeoutError) as e:
                    print("worker recovery",type(e).__name__,flush=True)
                    self.latest={}
                    self.healthy=False
                    await self.stop()
                    self.broken+=1
                    self.restarts+=1
                    if self.broken>=3:
                        with self.db:self.db.execute("update jobs set status='failed' where status='queued'")
                        self.broken=0
                    await asyncio.sleep(min(5,2**self.broken))
        finally:await self.stop()

def app_for(s,token):
    from tokenizers import Tokenizer
    models=s if isinstance(s,dict) else {"default":s}
    default=next(iter(models))
    tokenizers={}
    running={}
    def choose(req):
        name=req.headers.get("X-Model",default)
        if name not in models:raise web.HTTPNotFound(text="unknown model")
        return name,models[name]
    for name,instance in models.items():
        files=[Path(p)/"tokenizer.json" for p in instance.cmd if (Path(p)/"tokenizer.json").is_file()]
        tokenizers[name]=Tokenizer.from_file(str(files[0])) if len(files)==1 else None
    async def lifecycle(req):
        name,instance=choose(req)
        op=req.match_info["op"]
        if op=="start":
            if name not in running:
                running[name]=asyncio.create_task(instance.loop())
        elif op=="stop":
            if instance.db.execute("select 1 from jobs where status in ('active','queued') limit 1").fetchone():
                raise web.HTTPConflict(text="drain requests before unloading")
            task=running.get(name)
            if task:
                instance.healthy=False
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):await task
                running.pop(name,None)
                instance.latest={}
                instance.timeline.clear()
        else:raise web.HTTPNotFound()
        return web.json_response(dict(model=name,loaded=name in running))
    async def tokenize(req):
        tokenizer=tokenizers[choose(req)[0]]
        if tokenizer is None:raise web.HTTPServiceUnavailable(text="tokenizer.json unavailable")
        body=await req.json()
        if not isinstance(body,dict):raise ValueError
        if set(body)=={"text"} and type(body["text"]) is str and 0<len(body["text"])<=40960:
            ids=tokenizer.encode(body["text"],add_special_tokens=False).ids
            return web.json_response(dict(tokens=ids))
        if set(body)=={"tokens"} and type(body["tokens"]) is list and len(body["tokens"])<=40960:
            if not all(type(i) is int and 0<=i<151936 for i in body["tokens"]):raise ValueError
            return web.json_response(dict(text=tokenizer.decode(body["tokens"],skip_special_tokens=False)))
        raise ValueError
    @web.middleware
    async def auth(req,handler):
        if req.path!="/" and not hmac.compare_digest(req.headers.get("Authorization","").encode(),("Bearer "+token).encode()):
            raise web.HTTPUnauthorized()
        try:return await handler(req)
        except (KeyError,TypeError,ValueError):raise web.HTTPBadRequest(text="invalid input or conflicting id")
        except OverflowError:raise web.HTTPTooManyRequests()
    app=web.Application(middlewares=[auth],client_max_size=512*1024)
    async def index(req):
        return web.FileResponse(Path(__file__).with_name("index.html"))
    async def summary(req):
        name,s=choose(req)
        recent=s.db.execute("select id,status from jobs order by rowid desc limit 50").fetchall()
        return web.json_response(dict(state=s.latest,metrics=s.metrics,restarts=s.restarts,
            history=s.timeline,jobs=recent,ready=s.healthy,device=s.device,models=list(models),selected=name,loaded=name in running))
    async def post(req):
        j=await req.json()
        name,s=choose(req)
        if name not in running or running[name].cancelling() or running[name].done():
            raise web.HTTPServiceUnavailable(text="model offline")
        if not isinstance(j,dict) or set(j)-{"id","tokens","offset","draft","ignore_eos","max_tokens"}:raise ValueError
        if not isinstance(j.get("id"),str) or not j["id"].isascii() or not 1<=len(j["id"])<=96 or not j["id"].replace("-","").replace("_","").isalnum():raise ValueError
        if not isinstance(j["tokens"],list) or not 1<=len(j["tokens"])<=40960:raise ValueError
        if not all(type(t) is int and 0<=t<151936 for t in j["tokens"]):raise ValueError
        if any(type(v) is not int or not 0<=v<=40960 for v in (j["max_tokens"],j.get("offset",0),j.get("draft",0))):raise ValueError
        if type(j.get("ignore_eos",False)) is not bool:raise ValueError
        s.create(j)
        return web.json_response(s.job(j["id"]))
    async def get(req):
        name,s=choose(req)
        ident=req.match_info["id"]
        if req.method=="DELETE":s.cancel(ident)
        job=s.job(ident)
        if not job:raise web.HTTPNotFound()
        return web.json_response(job)
    async def lifetime(app):
        for name,instance in models.items():
            running[name]=asyncio.create_task(instance.loop())
        yield
        for task in running.values():task.cancel()
        await asyncio.gather(*running.values(),return_exceptions=True)
        for instance in models.values():
            instance.db.close()
            instance.lock.close()
    app.cleanup_ctx.append(lifetime)
    app.add_routes([web.get("/",index),web.post("/models/{op}",lifecycle),web.post("/tokenize",tokenize),web.get("/state",summary),web.post("/jobs",post),
        web.get("/jobs/{id}",get),web.delete("/jobs/{id}",get)])
    return app

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--db",default="runtime.sqlite")
    p.add_argument("--devices",help="Explicit comma-separated physical GPU IDs for cold failover")
    p.add_argument("--port",type=int,default=19545)
    p.add_argument("command",nargs="+")
    args=p.parse_args()
    key=os.environ["MOELAB_ADMIN_KEY"]
    if len(key)<24:raise ValueError("admin key must have >=24 characters")
    web.run_app(app_for(Supervisor(args.command,args.db,args.devices.split(',') if args.devices else ()),key),host="127.0.0.1",port=args.port,access_log=None)
