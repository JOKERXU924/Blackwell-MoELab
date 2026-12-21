import json,hashlib,math,struct,os,sys,importlib.metadata as m
from pathlib import Path
import torch
d=Path('models/olmoe')
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
checks={p.name:sha(p) for p in d.glob('*.json')}
for name,(size,h) in json.load(open('evidence/shards.json')).items():
    assert (d/name).stat().st_size==size and sha(d/name)==h
    checks[name]=h
weights=json.loads((d/'model.safetensors.index.json').read_text())
total=experts=0
for p in d.glob('*.safetensors'):
    with p.open('rb') as f:
        header=json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
    header.pop('__metadata__',None)
    for k,v in header.items():
        assert weights['weight_map'].pop(k)==p.name and v['dtype']=='BF16'
        n=math.prod(v['shape'])
        total+=n
        if '.experts.' in k:experts+=n
assert not weights['weight_map'] and total*2==weights['metadata']['total_size']
cfg=json.loads((d/'config.json').read_text())
assert cfg['num_experts_per_tok']==8 and cfg['num_experts']==64 and cfg['norm_topk_prob'] is False
result=dict(total=total,experts=experts,active_including_embeddings=total-experts+experts//8,sha256=checks,
    revision=(d/'REVISION.txt').read_text().strip(),python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,nccl=list(torch.cuda.nccl.version()),
    packages={k:m.version(k) for k in ['vllm','triton','nixl','transformers','nvidia-cuda-runtime-cu12','nvidia-nccl-cu12']})
print(json.dumps(result,indent=2))
lock=json.load(open('lock.json'))
for key in ['revision','sha256','packages','torch','cuda','nccl']:assert result[key]==lock[key],key
