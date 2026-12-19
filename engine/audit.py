"""Validate public and freshly generated correctness artifacts."""
import csv
import json
import math
from pathlib import Path
import sys


def verify(root):
    def require(ok, name):
        if not ok:
            raise ValueError(name)

    def rows(path):
        with (root / path).open() as f:
            return list(csv.DictReader(f))

    def read(path):
        return json.loads((root / path).read_text())

    result = read('report/summary.json')
    require(not result['diagnostic'] and result['device'].startswith('cuda:'), 'CUDA reference')
    require(result['tensors'] == 19779 and result['elements'] == 95866304, 'coverage')
    require(result['failed_tensors'] == result['failed_elements'] == 0, 'reference mismatch')
    require(result['greedy']['generated_ids'] == result['reference_ids'] and
            result['greedy']['stop_reason'] == 'length', 'greedy')
    require(result['mask_and_cache_prefix'] == 'PASS', 'mask/cache')
    for mode in ('generate', 'prefix256'):
        require(read(mode+'.json') == dict(cached_tokens=21, generated_ids=[151645],
                                           stop_reason='eos'), mode)
    layers = rows('validation/layers.csv')
    require(len(layers) == 11267 and all(float(r['max_abs']) == 0 for r in layers), 'layers')
    trace = rows('validation/trace.csv')
    require(len(trace) == 7650 and all(int(r['bad']) == 0 and math.isfinite(float(r['max_abs']))
                                     and r['ref_token'] == r['token'] for r in trace), 'trace')
    expected = {(path,n,i) for path in ('final','prefix128','prefix256')
                for n in (7,32,128,512,1025) for i in range(9)}
    for row in rows('validation/actual.csv'):
        key = row['path'],int(row['length']),int(row['step'])
        expected.remove(key)
        require(row['ref_token'] == row['token'] and int(row['logits_bad']) == 0 and
                math.isfinite(float(row['logits_max'])), key)
        require(int(row['kv_bad']) == (0 if key[2] in (0,8) else -1), key)
        if key == ('prefix256',1025,0):
            generation = read('long-result.json')
            require(generation['cached_tokens'] == 1025 and
                    generation['generated_ids'] == [int(row['token'])], 'long CLI')
    require(not expected, 'missing steps')
    print('CUDA reference, EOS, greedy, layers, attention and KV checks passed')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
