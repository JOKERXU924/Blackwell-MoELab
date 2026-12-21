from pathlib import Path
import json
p=Path('client.py')
s=Path('../p32/client.py').read_text().split("  for hz in cfg['sweep']:")[0]
s+="""
  seen={}
  for hz in cfg['sweep']:
   seen[hz]=await runpoint(hz,'sweep')
  for hz in range(9,3,-1):
   if any(x['sustainable'] for x in seen.values()):break
   seen[hz]=await runpoint(hz,'refine')
  for hz in range(13,21):
   if not seen[hz-1]['sustainable']:break
   seen[hz]=await runpoint(hz,'refine')
  confirm={}
  for hz in (11,12):
   confirm[hz]=await runpoint(hz,'confirm')
  for hz in sorted(seen,reverse=True):
   if not seen[hz]['sustainable']:continue
   if hz not in confirm:confirm[hz]=await runpoint(hz,'confirm')
   if confirm[hz]['sustainable']:
    if hz+1 not in confirm:confirm[hz+1]=await runpoint(hz+1,'confirm')
    print('CAPACITY',hz,flush=True)
    return
  raise RuntimeError('no confirmed capacity')
asyncio.run(main())
"""
p.write_text(s)
c=json.load(open('../p32/design.json'))
c.update(sweep=[10,11,12],arms=['graph','mixed','fusion','expert','fix'])
for k in ['stop_after_unstable','min_stop_rate']:del c[k]
Path('design.json').write_text(json.dumps(c,indent=2))
p=Path('sweep.sh')
p.write_text(Path('../p32/sweep.sh').read_text().replace('[[ -f passed ]]','').replace('bmm|graph|expert','graph|mixed|fusion|expert|fix').replace('p32-','p33-').replace('P32-','P33-').replace(' d=$(mktemp',' [[ -f "$src/$opt.pass" ]]\n d=$(mktemp'))
