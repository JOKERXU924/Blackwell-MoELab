"""Convert plain text to/from CLI JSON without loading model weights."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--encode", metavar="TEXT")
group.add_argument("--decode", type=Path, metavar="RESULT_JSON")
args = parser.parse_args()
file = args.model / "tokenizer.json"
spec = json.loads(Path(__file__).with_name("spec.json").read_text())
if hashlib.sha256(file.read_bytes()).hexdigest() != spec["files"][file.name]:
    parser.error("unexpected tokenizer revision")
tokenizer = Tokenizer.from_file(str(file))
if args.encode is not None:
    ids = tokenizer.encode(args.encode, add_special_tokens=False).ids
    if not ids:
        parser.error("empty input")
    print(json.dumps(ids))
else:
    result = json.loads(args.decode.read_text())
    print(tokenizer.decode(result["generated_ids"], skip_special_tokens=False))
