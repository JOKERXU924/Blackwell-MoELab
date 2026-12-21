# Public snapshot: configure the independent CUDA experiment root explicitly.
import os as _env
from pathlib import Path as _LabPath
__lab_root = _LabPath(_env.environ['MOELAB_CUDA_ROOT'])
"""Post-run release check. Explicit failures, including missing evidence."""
from pathlib import Path
import csv,sys,json,math
v=Path(__file__).resolve().parent.parent
q=__lab_root
def read(p):return list(csv.DictReader(p.open()))
def require(b,description):
 if not b:raise ValueError(description)
def check(scope):
 if scope=='cuda':
  a=read(sorted((q/'p20').glob('run.*/deployed.csv'),key=lambda f:f.stat().st_mtime)[-1])
  require(len(a)==19779 and all(float(r['max_abs'])==0 and int(r['outside_fp32'])==0 for r in a),'invalid fallback')
 elif scope=='cpu':
  a=read(next((q/'p19').glob('check.*/cpu.*/full/errors.csv')))
  require(len(a)==19779 and not any(int(r['failed']) for r in a),'CPU full trajectory differs')
 elif scope=='pd':
  a=read(v/'p22/proof.csv')
  require(len(a)==len({r['engine'] for r in a})==70 and all(int(r['D_tokens'])+1==int(r['output']) and r['P_released']==r['P_free_event']==r['D_free_event']=='1' for r in a),'incomplete KV transfer')
 elif scope in ('apc','aligned'):
  a=read(v/('p23' if scope=='apc' else 'p23aligned')/'quality.csv')
  require({x['mode'] for x in a}=={'native','apc'} and all(x['bad']=='0' and x['n']=='55' and x['diff']=='[]' and x['cold_hot_equal']=='True' for x in a),'ngram/APC mismatch')
 elif scope=='decode':
  a=read(v/'p21/decode.csv')
  require(len(a)==256 and all(int(x['step'])==i and x['same_id']=='True' and float(x['absmax'])<=.5 and float(x['rel'])<=.02 and float(x['cos'])>=.9998 for i,x in enumerate(a)),'decode mismatch')
 elif scope=='legacy':
  a=read(v/'p17/teacher_summary.csv')
  require(len(a)==5,'incomplete comparisons')
  for x in a:
   require(int(x['n'])==846 and math.isfinite(float(x['kl'])),'invalid comparison')
   require((float(x['kl'])<=.02 and float(x['ratio'])<=1.05) if x['candidate']=='q64' else int(x['fail_bf16'])==0,x['run_id']+' failed')
 elif scope in ('tp','epnative','exact','fullqkv','tp32','ep32'):
  a=[x for x in read(v/'p21'/(scope+'.csv')) if x['stage']=='logits']
  require(len(a)==16 and sum(int(x['n']) for x in a)==846 and all(int(x['bad'])==0 and int(x['topdiff'])==0 for x in a),'teacher-forced mismatch')
 else:raise ValueError('unknown check')
bad=[]
for s in sys.argv[1:] or ['cuda','fullqkv','decode','pd','aligned']:
 try:check(s);print(s,'PASS')
 except Exception as exc:print(s,'BLOCKED',repr(exc));bad.append(s)
sys.exit(bool(bad))
