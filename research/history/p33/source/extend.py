from pathlib import Path
a=Path('../p32/analyse.py').read_text()
a=a.replace(" for f in ['measure.py'", """ arm=d.name.split('-')[1]
 src=D if arm in ('graph','fusion','mixed','expert') else V/'p33fix'
 for f in ['measure.py'""").replace("==(D/f)","==(src/f)").replace(" if arm=='expert':assert 'P31 fused' in log and 'P31 grouped' in log","""  lines=[l for l in log.splitlines() if f'Worker_TP{rank}_EP{rank}' in l]
  for mark,should in [('P31 fused',arm in ['fusion','expert','trim','fix']),('P31 grouped',arm in ['mixed','expert','trim','fix']),('P33 split',arm in ['fix','split'])]:
   assert any(mark in l for l in lines)==should,(d,rank,mark)
 for f in (src/'moelab_ep').glob('*.py'):assert (d/'moelab_ep'/f.name).read_bytes()==f.read_bytes()
 for s in ["'tensor_parallel_size': 2","'enable_expert_parallel': True","'dtype': 'bfloat16'","'num_gpu_blocks_override': 256","'max_num_seqs': 8","'max_num_batched_tokens': 1024"]:assert s in log
 assert (d/'queue17.py').read_bytes()==(V/'p17/queue17.py').read_bytes()
 assert (d/'modes.sh').read_bytes()==(V/'p17/modes.sh').read_bytes()""")
a=a.replace('  res.append(p)',"""  long=[r for r in items if r['window'] and r['status']=='ok' and r['output']==64]
  assert len(long)==2*p['window_n']//5
  p.update(long_n=len(long),long50=st.median(r['e2e'] for r in long),long95=st.quantiles([r['e2e'] for r in long],n=100,method='inclusive')[94],long_e2e_pass=sum(r['e2e']<=plan['slo_ms']['e2e'] for r in long),long_good=sum(r['good'] for r in long))
  res.append(p)""")
a=a.replace("if l.startswith('p32-')","if l.startswith('p33-')")
Path('analyse.py').write_text(a)
