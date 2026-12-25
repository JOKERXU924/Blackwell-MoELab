import sys,json,hashlib
from pathlib import Path
from tokenizers import Tokenizer
source=Path("research/history/p15/source/corpus.txt").read_bytes()
ids=Tokenizer.from_file(str(Path(sys.argv[1])/"tokenizer.json")).encode(source.decode(),add_special_tokens=False).ids
assert len(ids)>=512
dest=Path(sys.argv[2])
dest.mkdir(exist_ok=True)
(dest/"tokens.json").write_text(json.dumps(dict(sha256=hashlib.sha256(source).hexdigest(),ids=ids[:512])))
