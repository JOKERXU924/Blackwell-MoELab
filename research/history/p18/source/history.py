# Public snapshot: configure the independent CUDA experiment root explicitly.
import os as _env
from pathlib import Path as _LabPath
__lab_root = _LabPath(_env.environ['MOELAB_CUDA_ROOT'])
import csv,json,pathlib
def read(p):return list(csv.DictReader(open(p)))
for m in ['native','native_qk','merged']:
 for rank in range(2):
  d='p12/raw/'+m+'/'
  x=[r for r in read(d+'collectives%d.csv'%rank) if r['step']=='0']
  print(m,rank,len(x),sum(int(r['bytes']) for r in x),sum(int(r['kernel_count']) for r in x))
a,b=[read('p12/raw/merged/layers%d.csv'%n) for n in range(2)]
assert len(a)==len(b)
for u,v in zip(a,b):
 assert (u['step'],u['layer'],u['counts'])==(v['step'],v['layer'],v['counts'])
 c=json.loads(u['counts'])
 assert sum(c)==8*int(u['t']) and sum(c[:32])==int(u['local']) and sum(c[32:])==int(v['local'])
print('paired layers',len(a))
d=__lab_root
for f,k in [('p03-verified/reports/cuda/errors.csv','failed'),('p03-verified/reports/cpu/errors.csv','failed'),('p06/fp/model.csv','outside_fp32')]:
 a=read(d/f);print(f,len(a),sum(int(x[k])>0 for x in a),sum(int(x[k]) for x in a))
a=read(d/'p08/run/logs/tensor_sha256.csv')
print('p08',len(a),sum(len(set(list(x.values())[5:]))!=1 for x in a))
