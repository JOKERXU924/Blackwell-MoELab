"""Streaming completions with bounded client concurrency and no automatic retries."""
import asyncio
import json
import os
from time import perf_counter_ns as clock
from urllib.parse import urlsplit


class ProtocolError(Exception):
    pass


class Stream:
    def __init__(self, mode):
        self.mode = mode
        self.events = []
        self.usage = None
        self.finish = None
        self.done = False

    def feed(self, data, timestamp):
        if data == "[DONE]":
            self.done = True
            return
        packet = json.loads(data)
        if "error" in packet:
            raise ProtocolError()
        if packet.get("usage"):
            self.usage = packet["usage"]
        choices = packet.get("choices", [])
        if not choices:
            return
        if len(choices) != 1 or choices[0].get("index",0) != 0:
            raise ProtocolError()
        choice = choices[0]
        ids = choice.get("token_ids")
        text = choice.get("text") or (choice.get("delta") or {}).get("content")
        if self.mode == "ids":
            if ids:
                if not isinstance(ids,list) or not all(type(i) is int and i >= 0 for i in ids):
                    raise ProtocolError()
                self.events.append([timestamp,len(ids)])
            elif text:
                raise ProtocolError()
        elif text:
            self.events.append([timestamp,None])
        self.finish = choice.get("finish_reason") or self.finish

    def counts(self, job):
        if not self.done or not self.events or self.finish not in ("stop","length"):
            raise ProtocolError()
        n = sum(e[1] for e in self.events) if self.mode == "ids" else None
        expected = len(job["prompt"]) if isinstance(job.get("prompt"),list) else None
        if self.usage:
            prompt = self.usage["prompt_tokens"]
            output = self.usage["completion_tokens"]
            if (n is not None and n != output) or (expected is not None and expected != prompt):
                raise ProtocolError()
        else:
            prompt,output = expected,n
        if (type(prompt) is not int or prompt < 1 or type(output) is not int
                or not 1 <= output <= job["max_tokens"]):
            raise ProtocolError()
        return prompt, output


async def read_sse(content, stream, origin):
    parts = []
    async for line in content:
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            parts.append(line[5:].lstrip(" "))
        elif not line and parts:
            stream.feed("\n".join(parts),clock()-origin)
            parts.clear()
            if stream.done:
                return
    if parts:
        stream.feed("\n".join(parts),clock()-origin)


async def run(cfg, jobs, base, model, env, emit):
    import aiohttp
    url = urlsplit(base)
    if url.scheme not in ("http","https") or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Use an HTTP(S) base URL without credentials or query")
    endpoint = base.rstrip("/") + "/" + cfg["endpoint"]
    key = os.getenv("MOELAB_API_KEY")
    if key and url.scheme != "https" and url.hostname not in ("localhost","127.0.0.1","::1"):
        raise ValueError("API credentials require HTTPS or loopback")
    headers = {"Authorization":"Bearer "+key} if key else {}
    env.update(aiohttp=aiohttp.__version__)
    timeout = aiohttp.ClientTimeout(total=cfg["timeout_s"])
    async with aiohttp.ClientSession(timeout=timeout,headers=headers,
            connector=aiohttp.TCPConnector(limit=0)) as client:
        async def trial(number, count):
            origin = clock()
            def now():
                return clock()-origin
            active = 0
            outcomes = []
            queue = iter(range(count))
            async def worker():
                nonlocal active
                for i in queue:
                    job = jobs[i % len(jobs)]
                    body = dict(job,model=model,temperature=cfg["temperature"],stream=True,
                                stream_options={"include_usage":True})
                    if cfg["timing"] == "ids":
                        body["return_token_ids"] = True
                    if cfg["ignore_eos"]:
                        body["ignore_eos"] = True
                    plan = None
                    if cfg["mode"] == "open":
                        plan = round(i*1e9/cfg["rate"])
                        while now() < plan:
                            await asyncio.sleep(max(0,(plan-now())/1e9))
                    response = Stream(cfg["timing"])
                    active += 1
                    sent = now()
                    row = dict(round=number,i=i,plan=sent if plan is None else plan,send=sent,
                               inflight=active,job=i%len(jobs),status="error",http=0,
                               timing=cfg["timing"],events=response.events)
                    try:
                        async with client.post(endpoint,json=body,allow_redirects=False) as r:
                            row["http"] = r.status
                            if r.status != 200:
                                row["status"] = "rejected" if 400 <= r.status < 500 else "http_error"
                            else:
                                await read_sse(r.content,response,origin)
                                row["input"],row["output"] = response.counts(job)
                                row.update(status="ok",finish=response.finish)
                    except asyncio.TimeoutError:
                        row["status"] = "timeout"
                    except aiohttp.ClientError:
                        row["status"] = "transport"
                    except (ProtocolError, ValueError, TypeError, KeyError, AttributeError):
                        row["status"] = "protocol"
                    finally:
                        row["end"] = now()
                        active -= 1
                    outcomes.append(row)
            await asyncio.gather(*(worker() for _ in range(min(cfg["concurrency"],count))))
            return sorted(outcomes,key=lambda r:r["i"])
        warm = await trial(-1,cfg["warmup"])
        env["warmup"] = [{"status":r["status"],"http":r["http"]} for r in warm]
        if any(r["status"] != "ok" for r in warm):
            raise RuntimeError("warmup failed, inspect environment.json")
        for number in range(cfg["rounds"]):
            for row in await trial(number,cfg["requests"]):
                emit(row)
