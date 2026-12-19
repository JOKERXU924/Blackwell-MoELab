"""Recompute per-shape timing distributions using only the standard library."""
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def summarize(root):
    groups = defaultdict(list)
    for rnd in (1, 2, 3):
        expected = {(path, length, sample, stage, step)
                    for path in ('sequence', 'final', 'prefix128', 'prefix256')
                    for length in (7, 32, 128, 512, 1025)
                    for sample in range(5)
                    for stage, step in [('prefill', 0), ('ttft', 0)] +
                    [('decode', i) for i in range(1, 9)]}
        with (root / f'r{rnd}/raw.csv').open() as f:
            for row in csv.DictReader(f):
                key = (row['path'], int(row['length']), int(row['sample']),
                       row['stage'], int(row['step']))
                if key not in expected or int(row['round']) != rnd:
                    raise ValueError(f'Unexpected or duplicate sample {key}')
                expected.remove(key)
                stage = 'first_decode' if key[3] == 'decode' and key[4] == 1 else key[3]
                for clock, value in [('wall', int(row['wall_ns']) / 1e6),
                                     ('event', float(row['event_ms']))]:
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError('Invalid timing')
                    groups[key[1], key[0], stage, clock].append(value)
        if expected:
            raise ValueError(f'Round {rnd} missing {len(expected)} samples')
    with (root / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['length','path','stage','clock','n','median_ms','p95_ms','sequence_over_path'])
        for key, values in sorted(groups.items()):
            n, path, stage, clock = key
            baseline = st.median(groups[n, 'sequence', stage, clock])
            mid = st.median(values)
            p95 = st.quantiles(values, n=100, method='inclusive')[94]
            writer.writerow([*key, len(values), mid, p95, baseline / mid])
            if path == 'prefix256' and clock == 'wall':
                print(n, stage, f'{baseline:.3f} -> {mid:.3f} ms ({baseline/mid:.3f}x)')


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
