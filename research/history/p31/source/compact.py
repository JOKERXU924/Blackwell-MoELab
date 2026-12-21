import json,os,hashlib
import numpy as np
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
rows=[]
z={}
for name in ('base','direct'):
 for arm in ('bmm','graph','mixed','expert'):
  tag=arm+'_'+name
  path=D/(tag+'.f32')
  with open(path,'rb') as fp:
   h=hashlib.file_digest(fp,'sha256').hexdigest()
  stats=json.load(open(D/(tag+'.stats')))
  assert len(stats)==2
  sizes=stats[0]['steps']
  mat=np.memmap(path,dtype=np.float32,mode='r',shape=(sum(sizes),50304))
  rows.append([tag,len(sizes),sum(sizes),stats[0]['replay'],stats[1]['replay'],h])
  z[tag]=mat[[0,len(mat)//2,len(mat)-1]].copy()
with (D/'logits_digest.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['tag','steps','rows','rank0_replay','rank1_replay','sha256']);w.writerows(rows)
np.savez_compressed(D/'sample_logits.npz',**z)
