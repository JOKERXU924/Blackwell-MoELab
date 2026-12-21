import json,os,signal,sys,subprocess as sp,time,urllib.request as u
from pathlib import Path
state=Path('running.json')
def alive(p):
    f=Path('/proc/%d/stat'%p)
    try:
        s=f.read_text().split()
        return s[21] if s[2]!='Z' else None
    except FileNotFoundError:return None
def stop():
    if not state.exists():return
    jobs=json.loads(state.read_text())
    for p,t in jobs:
        if t and alive(p)==t and os.getpgid(p)==p:os.kill(p,signal.SIGTERM)
    for i in range(100):
        if not any(t and alive(p)==t for p,t in jobs):
            state.unlink()
            time.sleep(4)
            return
        time.sleep(1)
    raise TimeoutError(jobs)
if sys.argv[1]=='stop':
    stop()
    sys.exit()
mode=sys.argv[1]
assert mode in ('native','owner','reuse','merged','native_qk')
kind='ep2'
q=False
model='olmoe'
tp=2
jobs=[]
folder=Path('raw',mode)
folder.mkdir(exist_ok=True)
state.open('x').write('[]')
try:
    for i in range(2 if kind=='replica' else 1):
        port=18750+i
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1' if tp==2 else str(i))
        env.pop('VLLM_ENABLE_V1_MULTIPROCESSING',None)
        env['P12_MODE']=mode
        args=json.load(open('p12_contract.json'))['launch']['argv']
        assert Path(args[0]).exists() and args[4]==env['OLMOE']
        if mode!='native':args+=['--hf-overrides',json.dumps(dict(architectures=['EP12OlmoeForCausalLM']))]
        assert all(x in Path('../evidence/help.txt').read_text() for x in args if x.startswith('--'))
        (folder/f'launch{i}.json').write_text(json.dumps(dict(argv=args,devices=env['CUDA_VISIBLE_DEVICES']),indent=2))
        with (folder/f'server{i}.log').open('w') as log:
            p=sp.Popen(args,stdout=log,stderr=sp.STDOUT,env=env,start_new_session=True,stdin=sp.DEVNULL)
        jobs.append((p.pid,alive(p.pid)))
        state.write_text(json.dumps(jobs))
    for i,(pid,t) in enumerate(jobs):
        for _ in range(420):
            if not t or alive(pid)!=t:raise RuntimeError('server exited')
            try:
                with u.urlopen(f'http://127.0.0.1:{18750+i}/v1/models',timeout=2) as r:
                    info=json.load(r)
                assert info['data'][0]['id']==model and alive(pid)==t
                (folder/f'models{i}.json').write_text(json.dumps(info))
                break
            except OSError:time.sleep(1)
        else:raise TimeoutError()
except BaseException:
    stop()
    raise
