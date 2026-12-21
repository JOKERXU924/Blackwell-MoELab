import numpy as np,json,csv
from pathlib import Path
R=Path('raw')
root=Path('id').read_text().strip()
paths=['sequence','teach','prefix','halfblas','wmma','tf']
def read(path):
 files=[R/'tf.csv'] if path=='tf' else [R/f'{path}{i}.csv' for i in range(4)]
 return [x for p in files for x in csv.DictReader(open(p))]
def save(p,rows):
 with open(p+'.csv','w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def logits(p,n):return np.fromfile(R/f'{p}{n}.bin',dtype='<f4').reshape(9,151936).astype(np.float64)
T=[];C=[]
for path in paths:
 data=read(path)
 for n in [32,128,512]:
  if path=='teach' and n==512:continue
  ref=logits('sequence',n);y=logits(path,n)
  assert np.isfinite(y).all()
  for base in (['sequence','halfblas'] if path=='wmma' else ['sequence']):
   ref=logits(base,n)
   for i,(a,b) in enumerate(zip(ref,y)):
    lp=lambda x:x-np.logaddexp.reduce(x)
    x,z=lp(a),lp(b)
    tol=json.load(open("evidence/qwen/spec.json"))["tolerance"]["F32"]["logits"]["short" if n+i<=32 else "long"]
    C.append(dict(outside_fp32=int((abs(a-b)>tol[0]+tol[1]*abs(a)).sum()) if path not in ("halfblas","wmma") else "",run_id=root+'-'+path+'0',base=base,path=path,n=n,step=i,max_abs=abs(a-b).max(),relative=np.linalg.norm(a-b)/np.linalg.norm(a),kl=(np.exp(x)*(x-z)).sum(),ref_top=int(a.argmax()),top=int(b.argmax()),same=a.argmax()==b.argmax()))
  for stage in ['ttft','decode']:
   samples=[r for r in data if int(r['length'])==n and int(r['round'])>0 and (int(r['step'])==0 if stage=='ttft' else int(r['step'])>=2)]
   v=[float(r['ms']) for r in samples]
   assert len(v)==(9 if stage=='ttft' else 63)
   T.append(dict(run_id=root+'-'+path+'[1-3]',path=path,n=n,stage=stage,samples=len(v),median_ms=np.median(v),p95_ms=np.percentile(v,95),mismatch=sum(int(r['token'])!=y[int(r['step'])].argmax() for r in samples)))
save('cuda_correctness',C)
for tag,names in [('fp32',paths[:3]),('fp16',paths[3:5]),('transformers',['tf'])]:
 save(tag,[t for t in T if t['path'] in names])
for path in paths:
 rows=[v for v in C if v['path']==path and v['base']=='sequence']
 print(path,max(x['max_abs'] for x in rows),sum(not x['same'] for x in rows),[round(t['median_ms'],3) for t in T if t['path']==path])
