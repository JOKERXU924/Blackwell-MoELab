from cache.pool import Pool
from kernels.expert import pack, ffn
from multi_gpu.place import Placement
from prefetch.predict import Predictor
import torch as t
from collections import Counter


class Engine:
    def __init__(
        self,
        model,
        cap,
        mode="single",
        policy="lru",
        prediction="none",
        train=(),
        banks=None,
    ):
        self.pred = Predictor()
        self.pred.fit(train)
        self.method = prediction
        self.pools = {}
        self.place = {}
        self.banks = {} if banks is None else banks
        self.stats = Counter()
        self.oracle = {}
        self.mode = mode
        for l, layer in enumerate(model.layers):
            m = layer.mlp
            if not hasattr(m, "gate"):
                continue
            if l not in self.banks:
                self.banks[l] = pack(m.experts)
                m.experts = t.nn.ModuleList()
            hot = self.pred.predict(
                "frequency", l, [], cap - 1 if policy == "static" else cap // 4
            )
            self.place[l] = Placement(mode, hot)
            self.pools[l] = {
                d: Pool(d, cap if mode == "single" else cap // 2, policy, hot)
                for d in ([1] if mode == "single" else [1, 0])
            }
            m.moe = lambda x, ids, w, i=l: self.dispatch(i, x, ids, w)

    def dispatch(self, l, x, ids, w):
        order = ids.flatten().argsort()
        sorted_x = x[order // ids.size(1)]
        counts = t.bincount(ids.flatten(), minlength=64).tolist()
        active = [i for i, n in enumerate(counts) if n]
        if l + 1 in self.pools:
            for e in self.pred.predict(self.method, l + 1, active, 2):
                self.pools[l + 1][1].load(e, self.banks[l + 1], True)
            if self.method == "oracle":
                for e in self.oracle.get(l + 1, [])[:2]:
                    self.pools[l + 1][1].load(e, self.banks[l + 1], True)
        self.pred.observe(l, active)
        pools = self.pools[l]
        queue = Counter()
        pieces = []
        j = 0
        for e in active:
            d = self.place[l].choose(e, pools, queue, counts[e])
            if self.mode == "replica" and e in self.place[l].hot:
                pools[0].load(e, self.banks[l])
                d = min((1, 0), key=lambda a: queue[a] + 0.7 * (a == 0))
            queue[d] += 1
            self.stats["gpu" + str(d)] += 1
            z = sorted_x[j : j + counts[e]]
            j += counts[e]
            if d == 0:
                self.stats["activation_bytes"] += 2 * z.nbytes
            p = pools[d]
            weight = p.acquire(e, self.banks[l])
            try:
                with t.cuda.device(d):
                    y = ffn(z.to(d, non_blocking=True), weight)
                    pieces.append(y.to(1, non_blocking=True))
            finally:
                p.release(e)
        out = t.empty_like(sorted_x)
        out[order] = t.cat(pieces)
        return (
            (out.view(*ids.shape, -1).to(w.dtype) * w.unsqueeze(-1)).sum(1).to(x.dtype)
        )

    def reset_request(self):
        self.pred.reset()
        for ps in self.pools.values():
            for p in ps.values():
                p.cancel()

    def report(self):
        s = self.stats.copy()
        for ps in self.pools.values():
            for p in ps.values():
                p.flush()
                s.update(p.stats)
        return dict(s)
