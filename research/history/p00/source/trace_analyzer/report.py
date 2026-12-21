import json, sys, os, pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulator.cache_simulator import replay
from prefetch.predict import Predictor
from collections import defaultdict, Counter

out = pathlib.Path(os.environ["OUT"])
raw = list(map(json.loads, open(sys.argv[1])))
rows = [r for r in raw if r["batch_size"] == 1]
train = [r for r in rows if r["request_id"] < 8]
test = [r for r in rows if r["request_id"] >= 8]


def key(r):
    return r["request_id"], r["position"], r["layer_id"]


by = {key(r): r for r in rows}
assert len(by) == len(rows)
batch = [
    len(set(r["expert_ids"]) & set(by[key(r)]["expert_ids"])) / 6
    for r in raw
    if r["batch_size"] == 2 and key(r) in by and by[key(r)]["token_id"] == r["token_id"]
]
layers = max(r["layer_id"] for r in rows)
X = np.zeros((layers, 64), int)
co = np.zeros((64, 64), int)
cross = co.copy()
time = []
reuse = []
stack = defaultdict(list)
request = np.zeros((16, 64 * layers))
for r in rows:
    l = r["layer_id"]
    es = r["expert_ids"]
    X[l - 1, es] += 1
    request[r["request_id"], (l - 1) * 64 + np.array(es)] += 1
    co[np.ix_(es, es)] += 1
    if l == 1:
        time.append(np.isin(np.arange(64), es))
    else:
        cross[np.ix_(by[(*key(r)[:2], l - 1)]["expert_ids"], es)] += 1
    for e in es:
        s = stack[l]
        if e in s:
            reuse.append(s.index(e))
            s.remove(e)
        s.insert(0, e)
np.fill_diagonal(co, 0)
corr = np.corrcoef(request)
np.savez_compressed(
    out / "matrices.npz",
    frequency=X,
    time=time,
    reuse=reuse,
    coactivation=co,
    adjacent=cross,
    request=corr,
)


def flatten(rr, l):
    return [e for r in rr if r["layer_id"] == l for e in r["expert_ids"]]


curves = {}
for phase in ["all", "prefill", "decode"]:
    subset = [
        r for r in test if phase == "all" or (r["step"] == 0) == (phase == "prefill")
    ]
    if not subset:
        continue
    seqs = [(flatten(subset, l), flatten(train, l)) for l in range(1, layers + 1)]
    policies = {}
    for name in ["none", "fifo", "lru", "lfu", "static", "cost", "oracle"]:
        policies[name] = [
            sum(replay(s, tr, k, name) for s, tr in seqs) / (6 * len(subset))
            for k in (4, 8, 16, 32, 48, 64)
        ]
    assert all(
        np.all(np.array(v) <= np.array(policies["oracle"]) + 1e-9)
        for v in policies.values()
    )
    curves[phase] = policies
pred = {}
for method in ("frequency", "history", "temporal", "cross", "oracle"):
    p = Predictor()
    p.fit(train)
    hits = n = total = 0
    for r in sorted(test, key=key):
        rid, pos, l = key(r)
        if pos == 0 and l == 1:
            p.reset()
        if l > 1 and r["step"]:
            ids = r["expert_ids"]
            guesses = (
                ids[:2]
                if method == "oracle"
                else p.predict(method, l, by[rid, pos, l - 1]["expert_ids"], 2)
            )
            hits += len(set(guesses) & set(ids))
            n += len(guesses)
            total += 6
        p.observe(l, r["expert_ids"])
    if total:
        pred[method] = dict(precision=hits / max(1, n), recall=hits / total, issued=n)
task = {}
for name in sorted(set(r["task"] for r in rows)):
    c = Counter(
        (r["layer_id"], e) for r in rows if r["task"] == name for e in r["expert_ids"]
    )
    task[name] = sum(n for _, n in c.most_common(layers * 8)) / c.total()
summary = dict(
    rows=len(rows),
    layers=layers,
    top8=float(np.sort(X)[:, -8:].sum() / X.sum()),
    batch_overlap=np.mean(batch),
    matched=len(batch),
    request_correlation=corr[np.triu_indices(16, 1)].mean(),
    task_top_eighth=task,
    curves=curves,
    pred=pred,
)
print(summary)
json.dump(summary, open(out / "summary.json", "x"), indent=2)
fig, ax = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
for a, m, title in zip(
    ax.flat,
    [X, np.array(time).T, co, cross],
    [
        "Frequency by layer",
        "First routed layer over tokens",
        "Coactivation (off diagonal)",
        "Adjacent-layer count",
    ],
):
    a.imshow(m, aspect="auto", interpolation="nearest")
    a.set_title(title)
ax[1, 1].hist(reuse, bins=np.arange(66))
ax[1, 1].set_title("Distinct intervening experts, warm only")
for n, v in curves["all"].items():
    ax[1, 2].plot([4, 8, 16, 32, 48, 64], v, label=n)
ax[1, 2].legend(fontsize=7)
ax[1, 2].set_title("Held-out token-order simulation")
fig.savefig(out / "routing.png", dpi=150)
