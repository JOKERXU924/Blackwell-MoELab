import os,json,time,fcntl,hashlib,contextlib
from pathlib import Path
root=Path('live')
def path(key,suffix):
 return root/(hashlib.sha256(key.encode()).hexdigest()+'.'+suffix)
def save(p,data):
 tmp=p.with_suffix(p.suffix+'.tmp'+str(os.getpid()))
 tmp.write_text(json.dumps(data))
 tmp.replace(p)
@contextlib.contextmanager
def guard():
 with (root/'lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  yield
def claim(key,kv):
 with guard():
  g=json.loads(path(key,'grant').read_text())
  if g['kv']!=kv or time.monotonic()>=g['until']-1 or g['engine']!=(root/'P.engine').read_text():
   raise ValueError('expired or mismatched generation')
  with path(key,'pin').open('x') as f:f.write((root/'D.identity').read_text())
def identity():
 return [os.getpid(),Path('/proc/self/stat').read_text().split()[21]]
def alive(pin):
 try:
  pid,start=json.loads(pin.read_text())
  stat=Path(f'/proc/{pid}/stat').read_text().split()
  return stat[21]==start and stat[2]!='Z'
 except FileNotFoundError:return False
