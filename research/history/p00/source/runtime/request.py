from threading import Lock, Event
import time, torch as t


class Requests:
    """Serialize model leases. KV and predictor history are request-private."""

    def __init__(self, model, engine=None):
        self.model = model
        self.engine = engine
        self.lock = Lock()
        self.guard = Lock()
        self.live = {}

    def cancel(self, key):
        with self.guard:
            if key in self.live:
                self.live[key].set()

    @t.inference_mode()
    def generate(self, key, ids, n, oracle=None):
        with self.guard:
            if key in self.live:
                raise ValueError("duplicate request")
            flag = self.live[key] = Event()
        try:
            with self.lock:
                try:
                    past = None
                    x = t.tensor([ids], device=1)
                    output = []
                    times = []
                    t.cuda.synchronize(1)
                    for step in range(n):
                        if flag.is_set():
                            raise InterruptedError(key)
                        if self.engine and oracle:
                            self.engine.oracle = oracle[step]
                        a = time.perf_counter()
                        res = self.model(x, past_key_values=past, use_cache=True)
                        past = res.past_key_values
                        x = res.logits[:, -1].argmax(-1, keepdim=True)
                        output.append(x.item())
                        times.append((time.perf_counter() - a) * 1000)
                    return output, times
                finally:
                    if self.engine:
                        self.engine.reset_request()
        finally:
            with self.guard:
                self.live.pop(key)
