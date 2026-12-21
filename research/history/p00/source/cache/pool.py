from collections import Counter
import torch as t

c = t.cuda


class Pool:
    """One scheduling thread. Copy stream waits for the previous user's release."""

    def __init__(self, device, cap, policy="lru", hot=()):
        assert cap > 0
        self.dev = device
        self.cap = cap
        self.policy = policy
        self.hot = set(list(hot)[: max(0, cap - 1)])
        self.buf = t.empty(cap, 3, 1408, 2048, dtype=t.bfloat16, device=device)
        self.streams = [c.Stream(device=device) for _ in range(2)]
        self.slots = {}
        self.pending = {}
        self.free = list(range(cap))
        self.last = {}
        self.birth = {}
        self.count = Counter()
        self.stats = Counter()
        self.clock = 0
        self.events = []
        self.spec = set()
        self.issued = {}

    def state(self, key):
        if key not in self.slots:
            return "NOT_RESIDENT"
        state, event = self.pending[key]
        return "RESIDENT" if event and event.query() else state

    def evict(self, key, stream):
        state, event = self.pending.pop(key)
        assert event is not None
        self.pending[key] = ("EVICTING", event)
        stream.wait_event(event)
        del self.pending[key]
        if key in self.spec:
            self.stats["wasted"] += 1
            self.issued.pop(key)
            self.spec.remove(key)
        return self.slots.pop(key)

    def load(self, key, host, spec=False):
        if key in self.slots:
            return True
        stream = self.streams[self.stats["loads"] % 2]
        if self.free:
            slot = self.free.pop()
        else:
            candidates = [k for k in self.slots if self.pending[k][1] is not None]
            if not candidates:
                return False

            def priority(k):
                if self.policy == "fifo":
                    return self.birth[k]
                if self.policy == "lfu":
                    return self.count[k], self.last[k]
                if self.policy in ("static", "replica"):
                    return k in self.hot, self.last[k]
                if self.policy == "cost":
                    return self.count[k] / (1 + self.clock - self.last[k])
                return self.last[k]

            victim = min(candidates, key=priority)
            if spec and (victim in self.hot or victim in self.spec):
                return False
            slot = self.evict(victim, stream)
        self.slots[key] = slot
        self.birth[key] = self.last[key] = self.clock
        with c.stream(stream):
            a, b = c.Event(True), c.Event(True)
            a.record()
            self.buf[slot].copy_(host[key], non_blocking=True)
            b.record()
        self.events.append(("load", a, b))
        self.pending[key] = ("LOADING", b)
        self.stats["loads"] += 1
        if spec:
            self.spec.add(key)
            self.issued[key] = a
            self.stats["prefetched"] += 1
        return True

    def acquire(self, key, host):
        self.clock += 1
        self.count[key] += 1
        self.stats["access"] += 1
        if self.policy == "none" and key in self.slots:
            st = c.current_stream(self.dev)
            self.free.append(self.evict(key, st))
            st.synchronize()
        if key in self.slots:
            self.stats["found"] += 1
            self.stats["ready"] += int(self.state(key) == "RESIDENT")
        else:
            if not self.load(key, host):
                raise RuntimeError("all slots leased")
        self.last[key] = self.clock
        stream = c.current_stream(self.dev)
        state, event = self.pending[key]
        if event is None:
            raise RuntimeError("duplicate lease")
        a, b = c.Event(True), c.Event(True)
        a.record(stream)
        stream.wait_event(event)
        b.record(stream)
        self.events.append(("wait", a, b))
        if key in self.spec:
            self.stats["used"] += 1
            self.events.append(("lead", self.issued.pop(key), b))
            self.spec.remove(key)
        self.pending[key] = ("IN_USE", None)
        return self.buf[self.slots[key]]

    def release(self, key):
        assert self.pending[key][1] is None
        self.pending[key] = ("IN_USE", c.current_stream(self.dev).record_event())

    def cancel(self):
        for k in list(self.spec):
            self.free.append(self.evict(k, c.current_stream(self.dev)))
        # Cancel speculative admission, never interrupt DMA or recycle early.
        c.current_stream(self.dev).synchronize()

    def flush(self):
        c.synchronize(self.dev)
        for k, a, b in self.events:
            self.stats[k + "_ms"] += a.elapsed_time(b)
        self.events.clear()
