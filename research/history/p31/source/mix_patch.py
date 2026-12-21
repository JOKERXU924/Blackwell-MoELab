from pathlib import Path
p=Path('stable.py')
s=p.read_text().replace('counts={}',"""counts={}
mixed=os.environ.get('P31') in ('mixed','expert')
from functools import lru_cache
@lru_cache(maxsize=256)
def groups(sizes):
 # Never move attention rows or merge a prefill GEMM into another request.
 parts=[]
 cursor=0
 for n in sizes:
  if n==1 and parts and parts[-1][2]:
   parts[-1]=(parts[-1][0],cursor+1,True)
  else:parts.append((cursor,cursor+n,n==1))
  cursor+=n
 return parts
""")
pos=s.index(' return torch.cat([fn(t,orig)',s.index('  return out'))
s=s[:pos]+""" if mixed and len(sizes)<len(x) and x.is_contiguous() and x.dtype==w.dtype==torch.bfloat16 and w.shape in ((2052,2048),(6148,2048),(64,2048)):
  pieces=[]
  for start,end,single in groups(sizes):
   u=x[start:end]
   if single and 2<=end-start<=8:
    key=('mixed',n,end-start)
    if key not in counts:
     print('P31 grouped',key,flush=True)
     counts[key]=0
    counts[key]+=1
    pieces.append(batch(u,w,n))
   else:pieces.append(fn(u,orig))
  return torch.cat(pieces)
"""+s[pos:]
s=s.replace('if enabled and len(lengths.get())==len(x):return linear(x,gate.weight),None','if enabled and (mixed or len(lengths.get())==len(x)):return linear(x,gate.weight),None')
p.write_text(s)
