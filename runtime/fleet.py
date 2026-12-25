"""Serve two independently managed models on explicit local GPU ordinals."""
import os,sys
from pathlib import Path
from aiohttp import web
from control import Supervisor,app_for

def make(binary,roots,devices,dbdir):
    if len(devices)!=2 or len(set(devices))!=2:raise ValueError("two different GPUs required")
    dbdir.mkdir(exist_ok=True,parents=True)
    models={}
    for name,model,gpu in zip(("qwen3","olmoe"),roots,devices):
        cmd=[str(binary.resolve()),str(model.resolve()),"fp32","128","16","32","4","16"]
        models[name]=Supervisor(cmd,dbdir/(name+".sqlite"),[gpu])
    return models

if __name__=="__main__":
    os.umask(0o077)
    key=os.environ["MOELAB_ADMIN_KEY"]
    if len(key)<24:raise ValueError("admin key too short")
    fleet=make(Path("build/dynamic"),[Path(s) for s in sys.argv[1:3]],os.environ["GPU_PAIR"].split(","),Path(sys.argv[3]))
    web.run_app(app_for(fleet,key),host="127.0.0.1",port=19545,access_log=None)
