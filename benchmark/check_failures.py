"""Optional loopback fault injection. Requires the installed llm extra."""
import asyncio
import json
from pathlib import Path

from aiohttp import web
from moelab_bench.llm import run
from moelab_bench.stats import summarize


async def handle(request):
    case = (await request.json())["prompt"][0]
    if case == 1:
        return web.Response(status=429, text="HIDDEN_RESPONSE")
    if case == 2:
        await asyncio.sleep(.5)
        return web.Response()
    s = 'data: {"choices":[{"token_ids":[1],"finish_reason":"stop"}]}\n\n'
    return web.Response(text=s+("data: [DONE]\n\n" if case == 0 else ""),
                        content_type="text/event-stream")


async def check():
    app = web.Application()
    app.router.add_post("/v1/completions", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        rows = []
        source = Path(__file__).parent / "examples/closed.json"
        cfg = dict(json.loads(source.read_text()), requests=4, warmup=1, rounds=1, timeout_s=.2)
        jobs = [dict(prompt=[i], max_tokens=1) for i in range(4)]
        await run(cfg, jobs, f"http://127.0.0.1:{port}/v1", "test", {}, rows.append)
        result = summarize("llm", rows, cfg)[0]
        print(result["status"], result["slo_fraction"])
        if (result["status"] != {"ok":1, "rejected":1, "timeout":1, "protocol":1}
                or result["slo_fraction"] != .25 or "HIDDEN_RESPONSE" in json.dumps(rows)):
            raise RuntimeError("unexpected failure accounting")
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    import os
    os.environ.pop("MOELAB_API_KEY", None)
    asyncio.run(check())
