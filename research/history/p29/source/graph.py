from pathlib import Path
import shlex,json
p=Path('run.sh')
s=p.read_text()
assert s.count('--enforce-eager')==1
line=' cmd=(python -m vllm'
flags=shlex.quote(json.dumps(dict(level=0,cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=list(range(1,9))),separators=(',',':')))
s=s.replace('--enforce-eager','"${execution[@]}"').replace(line,' execution=(--enforce-eager)\n if [[ $r == D ]];then execution=(--compilation-config '+flags+');fi\n'+line)
p.write_text(s)
