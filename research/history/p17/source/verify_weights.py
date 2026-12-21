from pathlib import Path
from hashlib import sha256
import json
cfg=json.load(open('evidence/lock.json'))
base=Path('../models/olmoe')
assert (base/'REVISION.txt').read_text().strip()==cfg['revision']==json.load(open('plan.json'))['revision']
for file,digest in cfg['sha256'].items():
 h=sha256()
 with (base/file).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 assert h.hexdigest()==digest,file
 print(digest,file,flush=True)
