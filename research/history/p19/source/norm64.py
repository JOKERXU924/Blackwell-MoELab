import sys,json,csv
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]); raw=d/'native'
m=json.load(open('../weights/manifest.json'))['tensors']
eps=json.load(open('snapshot/config.json'))['rms_norm_eps']
a,r=json.load(open('spec.json'))['tolerance']['F32']['norm']['short']
weights=np.memmap('../weights/weights.bin',mode='r',dtype='u1')
rows=[]
for name,c in json.load(open(raw/'results.json'))['teachers'].items():
 for seg in c['segments']:
  tab=c['tensors'][str(seg['start'])]
  def get(key):
   e=tab[key]
   return np.fromfile(raw/name/e['file'],dtype='<f4').reshape(e['shape']).astype('f8')
  for i in range(28):
   p=f'layer{i:02d}.'
   for src,out,key in [('embedding' if not i else f'layer{i-1:02d}.output','input_norm','input_layernorm'),(p+'attention_residual','post_attention_norm','post_attention_layernorm'),(p+'q_proj','q_norm','self_attn.q_norm'),(p+'k_proj','k_norm','self_attn.k_norm')]:
    record=m[f'model.layers.{i}.{key}.weight']
    w=np.frombuffer(weights,dtype='<f4',count=record['nbytes']//4,offset=record['offset']).astype('f8')
    x=get(src).reshape(-1,len(w));y=get(p+out).reshape(x.shape)
    ref=x/np.sqrt((x*x).mean(1,keepdims=True)+eps)*w
    err=abs(ref-y)
    assert np.isfinite(err).all()
    rows.append([name,seg['start'],p+out,err.size,float(err.max()),int((err>a+r*abs(ref)).sum())])
with open(d/'norm64.csv','w') as f:
 writer=csv.writer(f);writer.writerow('case start tensor elements max_abs bad'.split());writer.writerows(rows)
print(len(rows),sum(t[3] for t in rows),max(t[4] for t in rows),sum(t[5] for t in rows))
assert len(rows)==2128 and not any(t[5] for t in rows)
