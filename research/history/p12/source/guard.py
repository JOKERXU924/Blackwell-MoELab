from pathlib import Path
import json
a,b=[list(map(json.loads,open(f'raw/check{i}.jsonl'))) for i in range(2)]
assert len(a)==len(b)==72
for i,(x,y) in enumerate(zip(a,b)):
    assert x['seq']==y['seq']==i
    for k in ('op','case','layer','n','payload','repeat','group'):assert x[k]==y[k]
    assert x['error']['pass'] and y['error']['pass']
    l,r=sum(x['counts']),sum(y['counts'])
    assert l+r==8*x['n']
    if x['case']=='left':assert r==0
    if x['case']=='right':assert l==0
    if x['case']=='skew':assert r==1
    if x['case']=='split':assert l==r
print('dual PASS',max(t['error'].get('relative_l2',0) for t in a))
