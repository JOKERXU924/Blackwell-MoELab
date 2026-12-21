from pathlib import Path
import os,json
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained(os.environ['OLMOE'],local_files_only=True)
assert t.eos_token_id==50279
docs=Path('corpus.txt').read_text().strip().split('\n\n')
rows=[t.encode(x,add_special_tokens=False)+[50279] for x in docs]
assert len(rows)==16 and all(1<len(r)<1024 for r in rows)
Path('inputs.json').write_text(json.dumps(rows))
print('targets',sum(len(x)-1 for x in rows))
