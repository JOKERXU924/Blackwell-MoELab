# Public snapshot: configure the independent CUDA experiment root explicitly.
import os as _env
from pathlib import Path as _LabPath
__lab_root = _LabPath(_env.environ['MOELAB_CUDA_ROOT'])
"""Create clean sibling workspaces, without copying any result or model weights."""
import sys,pathlib,shutil,tempfile
v=pathlib.Path(__file__).resolve().parent.parent
allowed={'p19','p20','p21','p22','p23','p23aligned'}
stage=sys.argv[1]
assert stage in allowed
base=__lab_root if stage in ('p19','p20') else v
dst=pathlib.Path(tempfile.mkdtemp(prefix=stage+'-new-',dir=base))
src=base/stage
for p in src.iterdir():
 if p.is_dir() and p.name in ('vendor','moelab_ep','queue17-1.dist-info','evidence'):
  shutil.copytree(p,dst/p.name,ignore=shutil.ignore_patterns('__pycache__'))
 elif p.is_file() and (p.suffix in ('.py','.cpp','.hpp','.cu','.cuh','.inc','.sh','.json') or p.name in ('CMakeLists.txt','candidate.txt')):
  shutil.copy2(p,dst/p.name)
for d in ('raw','live'):(dst/d).mkdir()
print(dst)
