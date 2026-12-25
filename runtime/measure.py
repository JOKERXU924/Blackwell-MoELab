"""One worker per variant. Full-vocabulary likelihood on disjoint 64-token windows."""
import sys,os,subprocess,json,tempfile,threading,time,math
from pathlib import Path
import numpy as np
from check import launch
root=Path(sys.argv[1]).resolve()
pack=Path(sys.argv[2]).resolve()
out=Path(sys.argv[3]).resolve()
binary=Path(sys.argv[4]).resolve()
ids=json.loads((out/'tokens.json').read_text())['ids']
assert len(ids)==512
def metrics(logits,base,targets):
    result=[]
    for i in range(0,len(targets),8):
        def logp(t):
            a=t[i:i+8].astype(np.float64)
            a-=a.max(-1,keepdims=True)
            return a-np.log(np.exp(a).sum(-1,keepdims=True))
        a,b=logp(base),logp(logits)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        for j,target in enumerate(targets[i:i+8]):
            result.append([float(-b[j,target]),float(np.exp(a[j])@(a[j]-b[j])),int(a[j].argmax()!=b[j].argmax())])
    return result

with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    variants=sys.argv[5:] or ["fp32","awq-unpacked","awq","gptq-unpacked","gptq","fp8ref","fp8tc","fp8mlp","w8a8","awq-auto","gptq-auto"]
    assert variants[0]=="fp32"
    for variant in variants:
        mode=variant.split('-')[0]
        os.environ['MOELAB_W4']='auto' if variant.endswith('auto') else 'force'
        if variant.endswith('unpacked'):os.environ['MOELAB_W4_UNPACK']='1'
        else:os.environ.pop('MOELAB_W4_UNPACK',None)
        p,ask=launch(binary,pack if mode in ('awq','gptq') else root,mode,[64,16,32,4,16],folder)
        memory=[]
        def sample():
            while p.poll() is None:
                lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                for line in lines.splitlines():
                    pid,mem=line.split(', ')
                    if int(pid)==p.pid and mem.isdigit():memory.append(int(mem))
                time.sleep(.10)
        watcher=threading.Thread(target=sample,daemon=True)
        watcher.start()
        scores=[]
        times=[]
        try:
            for start in range(0,512,64):
                seq=ids[start:start+64]
                ask('submit',id='eval',tokens=seq,max_tokens=1,ignore_eos=True)
                for index in range(0,64,16):
                    r=ask('tick',trace=True)
                    assert r['rows']==16
                    logits=np.fromfile(folder/'logits.f32',dtype='<f4').reshape(16,151936)
                    base=folder/f'{start+index}.npy'
                    if mode=='fp32':np.save(base,logits)
                    scores.extend(metrics(logits,np.load(base),seq[index+1:index+17]))
            assert len(scores)==504
            for length,cap in ([] if os.getenv('QUALITY_ONLY') else [(16,32),(128,8),(128,32)]):
                for repeat in range(-2,7):
                    t0=time.perf_counter_ns()
                    ask('submit',id='bench',tokens=ids[:length],max_tokens=cap,ignore_eos=True)
                    tokens=[]
                    while len(tokens)<cap:
                        r=ask('tick')
                        e=r['events'][0]
                        tokens.extend(e.get('tokens',[]))
                        if len(tokens)==1:ttft=(time.perf_counter_ns()-t0)/1e6
                    wall=(time.perf_counter_ns()-t0)/1e6
                    assert r['state']['free']==64
                    times.append(dict(length=length,count=cap,repeat=repeat,ttft=ttft,tpot=(wall-ttft)/(cap-1),ms=wall,tokens=tokens))
            state=ask('state')
        finally:
            p.stdin.close()
            assert p.wait()==0
            watcher.join()
        nll,kl,changes=np.mean(scores,axis=0)
        ppl=math.exp(nll)
        if mode=='fp32':baseline=ppl
        summary=dict(mode=variant,ppl=ppl,ratio=ppl/baseline,kl=kl,changed=round(changes*len(scores)),peak_mib=max(memory))
        print(json.dumps(summary),flush=True)
        (out/(variant+'.json')).write_text(json.dumps(dict(summary=summary,state=state,times=times,scores=scores,memory=memory)))
