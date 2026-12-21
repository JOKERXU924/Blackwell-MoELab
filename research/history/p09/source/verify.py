from pathlib import Path
import subprocess as sp,json,os,sys,importlib.metadata as m
import torch
lock=json.load(open('lock.json'))
assert torch.__version__==lock['torch'] and torch.version.cuda==lock['cuda']
assert list(torch.cuda.nccl.version())==lock['nccl']
for k,v in lock['packages'].items():assert m.version(k)==v,(k,m.version(k),v)
assert Path(os.environ['QWEN'],'REVISION.txt').read_text().strip()==lock['qwen_revision']
for root,filename in [(os.environ['QWEN'],'qwen.sha256'),(m.distribution('vllm').locate_file('vllm'),'source.sha256')]:
    sp.run(['sha256sum','-c',str(Path('evidence',filename).resolve())],cwd=root,check=True)
assert torch.cuda.device_count()==2
for i in (0,1):
    assert torch.cuda.get_device_capability(i)==(12,0)
    assert torch.cuda.mem_get_info(i)[0]>25*1024**3,'insufficient free memory'
print('PASS')
