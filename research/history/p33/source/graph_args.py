import json,shlex
from pathlib import Path
p=Path('run.sh')
s=p.read_text()
assert s.count('--enforce-eager')==1
cfg=dict(level=0,cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=list(range(1,9)))
p.write_text(s.replace('--enforce-eager','--compilation-config '+shlex.quote(json.dumps(cfg,separators=(',',':')))))
