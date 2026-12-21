"""Recheck the recorded S2 run set without starting services."""
import csv,json,hashlib,sys
from pathlib import Path
from statistics import median
D=Path(__file__).resolve().parent
V=D.parent
def read(f):return [json.loads(x) for x in f.read_text().splitlines()]
q=read(V/'p29-check-2HdabHKt/raw/quality.jsonl')
assert len(q)==14 and all(x['same'] and x['absmax']==0 and x['relative']==0 and x['cos']>=.9998 for x in q)
files=['gateway.py','client.py','lease.py','plan.json','connector.py','queue17.py','run.sh','modes.sh','drain.py']
ref=V/'p25-all-OZ078oDp'
for d in sys.argv[1:]:
 p=V/d
 graph=d.startswith('p29g-')
 for f in files:
  expected=V/'p29g-check-gTuHPEOz' if graph and f=='run.sh' else ref
  assert (p/f).read_bytes()==(expected/f).read_bytes(),(d,f)
 for role in 'PD':
  log=next((p/'raw').glob('pd-'+role+'-*.log')).read_text(errors='replace')
  assert ('UCX_TCP_TX_SEG_SIZE=2M' in log and 'UCX_TCP_RX_SEG_SIZE=4M' in log)==(graph or d.startswith('p29-seg'))
  if graph:
   assert ('Graph capturing finished' in log)==(role=='D')
   assert ('FULL_DECODE_ONLY' in log.splitlines()[0])==(role=='D')
  assert 'rma_am(tcp/' in log
 raw=read(p/'raw/pd.jsonl')
 assert all(x['status']=='ok' for x in raw)
 assert len(raw)==160
 events=read(p/'raw/D.jsonl')
 done=[x for x in events if x['event']=='DONE']
 assert len(done)==len(raw)
 assert sum(e['bytes'] for e in done)==sum(((x['input']+15)//16)*2097152 for x in raw)
 print(d,'PASS',len(done),json.loads((p/'score.json').read_text())['all_good'])
print('PASS',len(q)*8,'logits positions')
print('S2 sha256',hashlib.sha256((ref/'plan.json').read_bytes()).hexdigest())
