from collections import Counter
import pathlib, json

table = {
    int(k): v
    for k, v in json.load(
        open(pathlib.Path(__file__).with_name("latency.json"))
    ).items()
}


class Placement:
    def __init__(self, mode, hot):
        self.mode = mode
        self.hot = set(hot)
        self.freq = Counter()
        self.route = {}

    def choose(self, e, pools, queue, m):
        self.freq[e] += 1
        if self.mode == "single":
            return 1
        base = e % 2
        if self.mode == "partition":
            return base
        if self.mode == "replica":
            return 1 if e in self.hot else base
        # Compare estimated completion in ms. Penalize changing ownership of a resident copy.
        row = table[min(table, key=lambda n: abs(n - m))]

        def cost(d):
            path = (
                ("local" if d else "remote")
                if e in pools[d].slots
                else ("miss" if d else "remote_miss")
            )
            hysteresis = (
                row["roundtrip"] / self.freq[e] if self.route.get(e, d) != d else 0
            )
            return row[path] + queue[d] * row["local"] + hysteresis

        target = min((1, 0), key=cost)
        self.route[e] = target
        return target
