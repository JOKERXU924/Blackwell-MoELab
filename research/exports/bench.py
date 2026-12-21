import os,sys,csv,json,subprocess,time,resource,shutil
from pathlib import Path
root=Path(sys.argv[1])
root.mkdir(parents=True,exist_ok=False)
log=root/'logs'
log.mkdir()
def cached():
    return int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('Cached:')).split()[1])
def gpu(name):
    (log/name).write_bytes(subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,index,memory.used,utilization.gpu','--format=csv']))
plan=[('old1','original',0),('s64a','stream',64),('s64b','stream',64),('old2','original',0),('s16','stream',16),('matched64','matched',64),('old3','original',0),('s64c','stream',64)]
(log/'plan.json').write_text(json.dumps(plan))
with (log/'rss.csv').open('w') as out:
    w=csv.writer(out)
    w.writerow('name mode block_mib pid hwm_kib anon_sample_max_kib file_sample_max_kib post_import_hwm_kib main_s wall_s bytes sha256 cache_before_kib cache_after_kib major_faults'.split())
    for name,mode,block in plan:
        if shutil.disk_usage(root).free<5<<30:raise RuntimeError("disk headroom")
        dest=root/name
        cmd=['taskset','-c',os.environ.get('CORES',str(min(os.sched_getaffinity(0)))),sys.executable,'worker.py',mode,'--model-dir',os.environ['MODEL'],'--output',str(dest)]
        if block:cmd+=['--block-mib',str(block)]
        gpu(name+'.before.csv')
        before=cached()
        with (log/(name+'.txt')).open('w') as stream,(log/(name+'.rss.csv')).open('w') as trace:
            samples=csv.writer(trace)
            samples.writerow(['seconds','rss_kib','anon_kib','file_kib','hwm_kib'])
            a=f=0
            start=time.monotonic()
            child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            status=Path('/proc')/str(child.pid)/'status'
            while True:
                pid,code,usage=os.wait4(child.pid,os.WNOHANG)
                if pid:
                    child.returncode=os.waitstatus_to_exitcode(code)
                    break
                try:
                    fields={s.split(':')[0]:int(s.split()[1]) for s in status.read_text().splitlines() if s.startswith(('VmRSS:','RssAnon:','RssFile:','VmHWM:'))}
                    if len(fields)==4:
                        a=max(a,fields['RssAnon']);f=max(f,fields['RssFile'])
                        samples.writerow([round(time.monotonic()-start,4),fields['VmRSS'],fields['RssAnon'],fields['RssFile'],fields['VmHWM']])
                except FileNotFoundError:pass
                time.sleep(.025)
            wall=time.monotonic()-start
        if child.returncode:raise RuntimeError((log/(name+'.txt')).read_text()[-1200:])
        after=cached()
        gpu(name+'.after.csv')
        result,timing=[json.loads(x) for x in (log/(name+'.txt')).read_text().splitlines()[-2:]]
        assert result['weight_sha256']=='843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74'
        w.writerow([name,mode,block,pid,usage.ru_maxrss,a,f,timing['post_import_hwm_kib'],timing['main_s'],wall,(dest/'weights.bin').stat().st_size,result['weight_sha256'],before,after,usage.ru_majflt])
        out.flush()
        print(name,usage.ru_maxrss,wall,flush=True)
