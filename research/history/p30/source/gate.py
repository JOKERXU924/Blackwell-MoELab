import json,csv,ast,sys
from pathlib import Path
ref=json.load(open('../p28/stable_base.json'))
assert len(ref)==150 and sum(map(len,ref.values()))==5040
assert ref==json.load(open('../p28/stable_direct.json'))
for name in ('stable_base','stable_direct'):
 assert ref==json.load(open(name+'.json'))
 print(name,'0/150 divergent')
for path in sys.argv[1:]:
 rows=list(csv.DictReader(open(path)))
 assert len(rows)==29 and all(r['pass_gate']=='True' and r['same']=='True' and float(r['absmax'])==float(r['weight_max'])==0 and r['kv_first']==r['att_first']==r['route_first']=='[]' for r in rows)
 print(path,'29/29 exact')
counts=[ast.literal_eval(line.split(' ',2)[2]) for line in open('run.log') if line.startswith('VERIFIED ')]
assert len(counts)==2 and all(a==b for a,b in counts)
print(sum(counts[-1][0].values()),'projection comparisons per rank')
json.dump(counts,open('counts.json','w'),indent=2)
