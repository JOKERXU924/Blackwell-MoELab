from analyse import *
points=[];requests=[];work=[]
for name in (V/'p33pair/service.log').read_text().splitlines():
 if not name.startswith('pair33-'):continue
 d=V/name
 arm=name.split('-')[1]
 assert (d/'locality.txt').read_text().strip()==('1' if arm=='local' else 'unset')
 for f in [D/'stable.py',D/'parity.py',*(D/'moelab_ep').glob('*.py')]:
  assert (d/f.relative_to(D)).read_bytes()==f.read_bytes()
 a,b,c,e=assess(d)
 assert not c
 points.extend(a);requests.extend(b);work.extend(e)
assert len([x for x in points if x['valid']])==4
write('paired_points',points);write('paired_requests',requests);write('paired_workloads',work)
