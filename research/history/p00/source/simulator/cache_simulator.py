from collections import Counter, defaultdict, deque


def replay(seq, train, k, policy, miss_ms=0.71, size=17301504):
    future = defaultdict(deque)
    for j, e in enumerate(seq):
        future[e].append(j)
    cache = {}
    count = Counter()
    last = {}
    hot = set(x for x, _ in Counter(train).most_common(k))
    hits = 0
    for j, e in enumerate(seq):
        future[e].popleft()
        count[e] += 1
        last[e] = j
        if policy == "none":
            continue
        if policy == "static" and e not in hot:
            continue
        if e in cache:
            hits += 1
            continue
        if len(cache) == k:

            def priority(x):
                if policy == "fifo":
                    return cache[x]
                if policy == "lru":
                    return last[x]
                if policy == "lfu":
                    return count[x], last[x]
                if policy == "cost":
                    return count[x] / (1 + j - last[x]) * miss_ms / size
                if policy == "oracle":
                    return -(future[x][0] if future[x] else len(seq))
                raise ValueError(policy)

            # Allow bypass for the ideal upper bound, including static hotset.
            if policy == "oracle" and priority(e) <= min(map(priority, cache)):
                continue
            del cache[min(cache, key=priority)]
        cache[e] = j
    return hits
