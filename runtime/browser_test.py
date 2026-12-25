"""Isolated Firefox WebDriver BiDi interaction test against the loopback server."""
import asyncio,json,os,signal,socket,tempfile,shutil
from pathlib import Path
import websockets

async def test(url,key,full=True):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    # The Firefox snap accepts a non-hidden profile directory under HOME.
    with tempfile.TemporaryDirectory(dir=Path.home(),prefix="moelab-browser-") as profile:
        Path(profile,"user.js").write_text('user_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("browser.aboutwelcome.enabled", false);\nuser_pref("browser.startup.page", 0);')
        process=await asyncio.create_subprocess_exec(shutil.which("firefox"),"--headless","--no-remote",
            "--profile",profile,"--remote-debugging-port",str(port),"about:blank",
            start_new_session=True,stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
        try:
            for _ in range(100):
                if process.returncode is not None:raise RuntimeError("Firefox exited")
                try:
                    ws=await websockets.connect(f"ws://127.0.0.1:{port}/session",proxy=None,open_timeout=2)
                    break
                except (OSError,TimeoutError):await asyncio.sleep(.2)
            else:raise RuntimeError("Firefox unavailable")
            seq=0
            async def rpc(method,**params):
                nonlocal seq
                seq+=1
                await ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                while True:
                    msg=json.loads(await asyncio.wait_for(ws.recv(),20))
                    if msg.get("id")!=seq:continue
                    if "error" in msg:raise RuntimeError(msg["error"])
                    return msg["result"]
            await rpc("session.new",capabilities={})
            context=(await rpc("browsingContext.create",type="tab"))["context"]
            await rpc("browsingContext.navigate",context=context,url=url,wait="complete")
            async def js(expression):
                r=await rpc("script.evaluate",expression=expression,target=dict(context=context),awaitPromise=True)
                if r["type"]!="success":raise RuntimeError(r["exceptionDetails"]["text"])
                return r["result"].get("value")
            async def wait(expr):
                for _ in range(180):
                    if await js(expr):return
                    await asyncio.sleep(.2)
                raise RuntimeError(expr+" status="+str(await js('el("status").textContent')))
            assert await js('document.getElementById("submit")!==null')
            if full:
                await js('el("key").value='+json.dumps(key)+';el("connect").click()')
                await wait('el("status").textContent.includes("qwen3")')
                await js('el("format").value="text";el("prompt").value="Hello";el("cap").value=4;el("submit").click()')
                await wait('el("output").textContent.includes("length")')
                assert await js('JSON.parse(el("output").textContent).tokens.length===4')
                await js('el("model").value="olmoe";el("model").onchange()')
                await wait('el("status").textContent.includes("olmoe")')
                await js('el("submit").click()')
                await wait('matrix.length===16 && matrix[0].length===64 && el("output").textContent.includes("length")')
                await js('el("cap").value=512;el("submit").click()')
                await wait('document.querySelectorAll("#jobs button").length>=3')
                await js('Array.from(document.querySelectorAll("#jobs button")).find(b=>b.textContent==="取消").click()')
                await wait('el("output").textContent.includes("cancelled")')
                await js('el("stop").click()')
                await wait('el("status").textContent==="已卸载"')
                await js('el("start").click()')
                await wait('el("status").textContent.includes("olmoe")')
            print("Firefox PASS", "text, generation, switch, routes, cancel, unload, reload" if full else "DOM",flush=True)
            await ws.close()
        finally:
            if process.returncode is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:await asyncio.wait_for(process.wait(),10)
                except TimeoutError:
                    os.killpg(process.pid,signal.SIGKILL)
                    await process.wait()

if __name__=="__main__":
    import sys,secrets
    from aiohttp.test_utils import TestServer
    from control import app_for
    from fleet import make
    async def run():
        key=secrets.token_hex(24)
        with tempfile.TemporaryDirectory() as tmp:
            models=make(Path("build/dynamic"),list(map(Path,sys.argv[1:3])),os.environ["GPU_PAIR"].split(","),Path(tmp))
            async with TestServer(app_for(models,key)) as server:
                await test(str(server.make_url('/')),key)
    asyncio.run(run())
