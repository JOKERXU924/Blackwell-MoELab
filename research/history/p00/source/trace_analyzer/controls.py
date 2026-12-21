import os, json, sys, random, numpy as np
from collections import defaultdict
from prefetch.predict import Predictor
from simulator.cache_simulator import replay

rng = random.Random(42)
rows = [r for r in map(json.loads, open(sys.argv[1])) if r["batch_size"] == 1]
p = Predictor()
p.fit([r for r in rows if r["request_id"] < 8])
groups = defaultdict(list)
for r in rows:
    if r["request_id"] >= 8 and r["step"]:
        groups[r["layer_id"]].append(r["expert_ids"])


def measure(shuffle):
    hits = correct = 0
    for l, g in groups.items():
        if l > 1:
            source = groups[l - 1].copy()
            if shuffle:
                rng.shuffle(source)
            for prev, ids in zip(source, g):
                correct += len(set(p.predict("cross", l, prev, 2)) & set(ids))
        target = g.copy()
        if shuffle:
            rng.shuffle(target)
        hits += replay([e for ids in target for e in ids], [], 16, "lru")
    return hits / (26 * 64 * 6), correct / (25 * 64 * 2)


observed = measure(False)
null = [measure(True) for _ in range(100)]
print(
    "observed",
    observed,
    "control mean",
    np.mean(null, axis=0),
    "control range",
    np.percentile(null, [2.5, 97.5], axis=0),
)
json.dump(
    dict(observed=observed, permutations=null),
    open(os.environ["OUT"] + "/control.json", "x"),
)
