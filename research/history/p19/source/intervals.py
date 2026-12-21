import csv,sys,pathlib,json
d=pathlib.Path(sys.argv[1])
def rows(p):return list(csv.DictReader(open(p)))
a=rows(d/'report/errors.csv');b=rows(next(d.glob('cpu.*/full/errors.csv')))
assert len(a)==len(b)==19779
assert all(float(x['max_abs'])==0 for x in a)
conflicts=[]
for x,y in zip(a,b):
 assert all(x[k]==y[k] for k in ['case','start','tensor','kind','elements','atol','rtol'])
 # GPU reference matches every element in native. Test CPU's reported witness.
 u,v=float(y['ref']),float(y['actual'])
 atol,rtol=float(y['atol']),float(y['rtol'])
 gap=abs(u-v)-2*atol-rtol*(abs(u)+abs(v))
 if gap>1e-9:
  conflicts.append(dict(y,gap=gap))
with open(d/'conflicts.csv','w') as f:
 w=csv.DictWriter(f,list(b[0])+['gap']);w.writeheader();w.writerows(conflicts)
print('nonoverlapping witnesses',len(conflicts),'failed elements',sum(int(y['failed']) for y in b))
if conflicts:print(max(conflicts,key=lambda x:x['gap']))
